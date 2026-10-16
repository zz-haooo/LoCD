#!/bin/bash
# Evaluate an experiment's checkpoints on math benchmarks.
#
# Each FSDP checkpoint is merged into a HF dir (vLLM cannot load shards),
# evaluated, then deleted unless KEEP_MERGED=1.
# Protocol: non-thinking, val_n=12, temperature=1.0, top_p=0.8 (see evaluate.py).
#
# Usage:
#   EXP=locd-math-s1 bash run_eval.sh
#   EXP=... STEPS="20 40" DATASETS="aime24" bash run_eval.sh
#   EVAL_BASE=1 BASE_MODEL=$LOCD_MODEL bash run_eval.sh   # base only
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

EXP=${EXP:-}
EXP_DIR=${EXP_DIR:-${OUT_DIR}/${EXP}}
STEPS=${STEPS:-"20 40 60 80 100"}
DATASETS=${DATASETS:-"aime24 aime25 hmmt25"}
EVAL_DIR=${EVAL_DIR:-${OUT_DIR}/eval/${EXP:-base}}
MERGE_ROOT=${MERGE_ROOT:-${OUT_DIR}/_merged/${EXP:-base}}
KEEP_MERGED=${KEEP_MERGED:-0}          # 1 = keep merged HF dirs (disk-hungry)
EVAL_BASE=${EVAL_BASE:-0}              # 1 = also evaluate the un-tuned base model
BASE_MODEL=${BASE_MODEL:-${MODEL_PATH}}
TP=${TP:-8}
VAL_N=${VAL_N:-12}
# Tensor compared by the identical-to-base guard (must exist in merged and base).
GUARD_KEY=${GUARD_KEY:-model.layers.0.self_attn.q_proj.weight}

mkdir -p "${EVAL_DIR}"
cd "${LOCD_ROOT}"

run_one() {   # $1 = model dir, $2 = tag (base|stepN)
    local model="$1" tag="$2" ds out
    for ds in ${DATASETS}; do
        out="${EVAL_DIR}/eval_${ds}_${tag}.json"
        if [ -f "${out}" ]; then
            echo "[skip] ${out} exists"; N_OK=$((N_OK+1)); continue
        fi
        echo "=== eval ${tag} on ${ds} ==="
        if python3 -m locd.runtime.evaluate \
            --model "${model}" --dataset "${ds}" \
            --val_n "${VAL_N}" --tp "${TP}" \
            --out "${out}" && [ -f "${out}" ]; then
            N_OK=$((N_OK+1))
        else
            echo "!! FAILED ${tag}/${ds}"; N_FAIL=$((N_FAIL+1))
        fi
    done
}
N_OK=0; N_FAIL=0

if [ "${EVAL_BASE}" = "1" ]; then
    run_one "${BASE_MODEL}" base
fi

if [ -n "${EXP}" ]; then
    [ -d "${EXP_DIR}" ] || { echo "[ABORT] no such experiment dir: ${EXP_DIR}" >&2; exit 1; }
    for st in ${STEPS}; do
        ckpt="${EXP_DIR}/global_step_${st}/actor"
        [ -d "${ckpt}" ] || { echo "[skip] no ckpt: ${ckpt}"; continue; }

        # all target results already present -> don't waste a merge
        need=0
        for ds in ${DATASETS}; do
            [ -f "${EVAL_DIR}/eval_${ds}_step${st}.json" ] || need=1
        done
        [ "${need}" = "0" ] && { echo "[skip] step${st} fully evaluated"; continue; }

        merged="${MERGE_ROOT}/step_${st}"
        if [ ! -f "${merged}/config.json" ]; then
            echo "=== merge step${st} -> ${merged} ==="
            mkdir -p "${merged}"
            python3 "${LOCD_ROOT}/verl/scripts/model_merger.py" merge \
                --backend fsdp --local_dir "${ckpt}" --target_dir "${merged}" \
                || { echo "!! merge FAILED step${st}"; continue; }
        fi

        # Refuse to score a checkpoint bit-identical to the base model (a dead
        # gradient path would otherwise report base numbers under the run's name).
        if ! python3 - "${merged}" "${BASE_MODEL}" "${GUARD_KEY}" <<'PY'
import glob
import os
import sys

from safetensors import safe_open


def load(d, key):
    for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        with safe_open(f, framework="pt") as h:
            if key in h.keys():
                return h.get_tensor(key).float()
    return None


merged_dir, base_dir, key = sys.argv[1], sys.argv[2], sys.argv[3]
a, b = load(merged_dir, key), load(base_dir, key)
if a is None or b is None:
    print(f"[guard] key {key} not found (merged={a is not None}, base={b is not None}); "
          "skipping check")
    sys.exit(0)
if a.shape != b.shape:
    print(f"[guard] shape mismatch {tuple(a.shape)} vs {tuple(b.shape)}; skipping check")
    sys.exit(0)
d = (a - b).abs()
print(f"[guard] {key}: max|delta|={float(d.max()):.3e} mean|delta|={float(d.mean()):.3e} "
      f"(base mean|w|={float(b.abs().mean()):.3e})")
if float(d.max()) == 0.0:
    print("[guard] ABORT: merged weights are BIT-IDENTICAL to the base model -- "
          "the training run did not update anything (check actor/grad_norm and "
          "actor/loss_* in its log)", file=sys.stderr)
    sys.exit(1)
sys.exit(0)
PY
        then
            echo "!! step${st} rejected by the identical-to-base guard" >&2
            N_FAIL=$((N_FAIL+1))
            [ "${KEEP_MERGED}" != "1" ] && rm -rf "${merged}"
            continue
        fi

        run_one "${merged}" "step${st}"

        if [ "${KEEP_MERGED}" != "1" ]; then
            echo "[cleanup] rm -rf ${merged}"
            rm -rf "${merged}"
        fi
    done
fi

echo "=== summary (avg@${VAL_N}) ==="
python3 -m locd.runtime.evaluate summarize --dir "${EVAL_DIR}"
echo "results in ${EVAL_DIR}"
echo "[run_eval] produced=${N_OK} failed=${N_FAIL}"
# Fail when nothing was scored.
if [ "${N_OK}" -eq 0 ]; then
    echo "[ABORT] no evaluation produced a result" >&2
    exit 1
fi
# Fail on partial results too.
if [ "${N_FAIL}" -gt 0 ]; then
    echo "[ABORT] ${N_FAIL} of $((N_OK + N_FAIL)) requested cells failed" >&2
    exit 1
fi
