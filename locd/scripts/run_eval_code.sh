#!/bin/bash
# Evaluate a CODE experiment's checkpoints on CF-422 (merge -> evaluate -> delete).
# Protocol: avg@12, temperature 0.7, non-thinking. LCB: see eval_code_lcb.sh.
#
# Usage:
#   EXP=locd-code-s1 bash run_eval_code.sh
#   EXP=... STEPS="40 100" KEEP_MERGED=1 bash run_eval_code.sh
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

EXP=${EXP:-}
EXP_DIR=${EXP_DIR:-${OUT_DIR}/${EXP}}
STEPS=${STEPS:-"20 40 60 80 100"}
EVAL_DIR=${EVAL_DIR:-${OUT_DIR}/eval/${EXP:-code-base}}
MERGE_ROOT=${MERGE_ROOT:-${OUT_DIR}/_merged/${EXP}}
KEEP_MERGED=${KEEP_MERGED:-0}
EVAL_BASE=${EVAL_BASE:-0}
BASE_MODEL=${BASE_MODEL:-${MODEL_PATH}}
TP=${TP:-8}
VAL_N=${VAL_N:-12}
GUARD_KEY=${GUARD_KEY:-model.layers.0.self_attn.q_proj.weight}

mkdir -p "${EVAL_DIR}"
cd "${LOCD_ROOT}"

N_OK=0; N_FAIL=0

run_one() {   # $1 = model dir, $2 = tag
    local out="${EVAL_DIR}/eval_cf422_${2}.json"
    if [ -f "${out}" ]; then
        echo "[skip] ${out} exists"; N_OK=$((N_OK+1)); return
    fi
    echo "=== eval-code ${2} (n=${VAL_N}) ==="
    if python3 -m locd.runtime.evaluate_code run \
        --model "${1}" --out "${out}" --tag "${2}" --n "${VAL_N}" --tp "${TP}" \
        --max_tokens "${EVAL_MAX_TOKENS:-4096}" --max_model_len "${EVAL_MAX_MODEL_LEN:-8192}" \
        --workers "${EVAL_WORKERS:-32}" \
        && [ -f "${out}" ]; then
        N_OK=$((N_OK+1))
    else
        echo "!! FAILED ${2}"; N_FAIL=$((N_FAIL+1))
    fi
}

if [ "${EVAL_BASE}" = "1" ]; then
    run_one "${BASE_MODEL}" base
fi

if [ -n "${EXP}" ]; then
    [ -d "${EXP_DIR}" ] || { echo "[ABORT] no such experiment dir: ${EXP_DIR}" >&2; exit 1; }
    for st in ${STEPS}; do
        ckpt="${EXP_DIR}/global_step_${st}/actor"
        [ -d "${ckpt}" ] || { echo "[skip] no ckpt: ${ckpt}"; continue; }

        need=0
        [ -f "${EVAL_DIR}/eval_cf422_step${st}.json" ] || need=1
        [ "${need}" = "0" ] && { echo "[skip] step${st} evaluated"; continue; }

        merged="${MERGE_ROOT}/step_${st}"
        if [ ! -f "${merged}/config.json" ]; then
            echo "=== merge step${st} -> ${merged} ==="
            mkdir -p "${merged}"
            python3 "${LOCD_ROOT}/verl/scripts/model_merger.py" merge \
                --backend fsdp --local_dir "${ckpt}" --target_dir "${merged}" \
                || { echo "!! merge FAILED step${st}"; continue; }
        fi

        # Refuse to score a checkpoint bit-identical to the base model.
        if ! python3 - "${merged}" "${BASE_MODEL}" "${GUARD_KEY}" <<'PY'
import glob, os, sys
from safetensors import safe_open

def load(d, key):
    for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        with safe_open(f, framework="pt") as h:
            if key in h.keys():
                return h.get_tensor(key).float()
    return None

merged_dir, base_dir, key = sys.argv[1:4]
a, b = load(merged_dir, key), load(base_dir, key)
if a is None or b is None:
    print(f"[guard] key not found; skipping check"); sys.exit(0)
if a.shape != b.shape:
    print(f"[guard] shape mismatch; skipping check"); sys.exit(0)
d = (a - b).abs()
print(f"[guard] max|delta|={float(d.max()):.3e} mean|delta|={float(d.mean()):.3e}")
if float(d.max()) == 0.0:
    print("[guard] ABORT: merged weights BIT-IDENTICAL to base", file=sys.stderr)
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

echo "=== summary (CF-422, avg@${VAL_N}) ==="
python3 -m locd.runtime.evaluate_code summarize --dir "${EVAL_DIR}"
echo "[run_eval_code] produced=${N_OK} failed=${N_FAIL}"
[ "${N_OK}" -eq 0 ] && { echo "[ABORT] no evaluation produced a result" >&2; exit 1; }
[ "${N_FAIL}" -gt 0 ] && { echo "[ABORT] ${N_FAIL} cells failed" >&2; exit 1; }
