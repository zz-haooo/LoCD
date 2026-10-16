#!/bin/bash
# ALFWorld episode evaluation of one training run.
#
#   1. for each step in GRID: merge -> sanity check -> episode probe on dev
#      (150 games of alfworld_task_dev);
#   2. pick the dev-best step (first on ties);
#   3. at that step: valid_unseen (134 games) x seeds 1,2,3 and valid_seen (140) x seed 1.
# Sampling: T=0.7, top_p=0.95, 512 new tokens per step, max 50 steps, history 2,
# non-thinking. Metric: success = TextWorld `won`.
#
# Usage:
#   EXP=locd-alfworld-s1 bash eval_alfworld_ep.sh
# Output: <runs>/eval/<EXP>/dev_step<S>.json, valid_*_step<S>.json, best_step.txt
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

EXP=${EXP:?EXP (run dir name under runs/) required}
GRID=${GRID:-"20 40 60 80 100"}
N_DEV=${N_DEV:-150}
SEEDS=${SEEDS:-"1 2 3"}
TP=${TP:-8}
EXP_DIR=${EXP_DIR:-${OUT_DIR}/${EXP}}
EVAL_DIR=${EVAL_DIR:-${OUT_DIR}/eval/${EXP}}
MERGE_ROOT=${MERGE_ROOT:-${OUT_DIR}/_merged/${EXP}-awep}
export ALFWORLD_EP_WORKERS=${ALFWORLD_EP_WORKERS:-8}
export ALFWORLD_EP_ENV_CAP=${ALFWORLD_EP_ENV_CAP:-32}
export ALFWORLD_EP_GAME_SLOTS=${ALFWORLD_EP_GAME_SLOTS:-4}
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn
mkdir -p "${EVAL_DIR}"
cd "${LOCD_ROOT}"

merge_step() {   # $1 = step -> prints merged dir, or returns 1
    local st="$1" ckpt="${EXP_DIR}/global_step_$1/actor" m="${MERGE_ROOT}/step_$1"
    [ -d "${ckpt}" ] || { echo "[eval_alf] no checkpoint ${ckpt}" >&2; return 1; }
    if [ ! -f "${m}/config.json" ]; then
        echo "[eval_alf] merge step${st} -> ${m}" >&2
        mkdir -p "${m}"
        python3 "${LOCD_ROOT}/verl/scripts/model_merger.py" merge \
            --backend fsdp --local_dir "${ckpt}" --target_dir "${m}" >&2 || return 1
        python3 -m locd.runtime.merge_sanity "${m}" >&2 \
            || { echo "[eval_alf] step${st} merge FAILED sanity" >&2; return 1; }
    fi
    echo "${m}"
}

probe() {        # $1 = merged dir, $2 = split, $3 = n_games (0 = all), $4 = seed, $5 = out
    python3 -m locd.probes.alfworld_episode_probe \
        --model "$1" --split "$2" --n_games "$3" --seed "$4" --tp "${TP}" \
        --workers "${ALFWORLD_EP_WORKERS}" --out "$5"
}

rate() { python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['success_rate'])" "$1"; }

best_step=""; best_acc=-1
for st in ${GRID}; do
    out="${EVAL_DIR}/dev_step${st}.json"
    if [ ! -f "${out}" ]; then
        m=$(merge_step "${st}") || continue
        probe "${m}" dev "${N_DEV}" 1 "${out}" || { echo "[eval_alf] dev step${st} FAILED"; continue; }
    fi
    acc=$(rate "${out}")
    echo "[eval_alf] ${EXP} dev@${st} success=${acc}"
    if python3 -c "import sys;sys.exit(0 if float(sys.argv[1])>float(sys.argv[2]) else 1)" "${acc}" "${best_acc}"; then
        best_acc=${acc}; best_step=${st}
    fi
done
[ -n "${best_step}" ] || { echo "[eval_alf] ABORT: no dev cell succeeded"; exit 1; }
echo "${best_step}" > "${EVAL_DIR}/best_step.txt"
echo "[eval_alf] ${EXP} dev-best step=${best_step} success=${best_acc}"

rc=0
for spec in $(for s in ${SEEDS}; do echo "valid_unseen:${s}"; done) "valid_seen:1"; do
    split=${spec%%:*}; seed=${spec##*:}
    out="${EVAL_DIR}/${split}_s${seed}_step${best_step}.json"
    if [ ! -f "${out}" ]; then
        m=$(merge_step "${best_step}") && probe "${m}" "${split}" 0 "${seed}" "${out}" || { rc=1; continue; }
    fi
    echo "[eval_alf] ${EXP} ${split}(seed ${seed})@${best_step} success=$(rate "${out}")"
done

rm -rf "${MERGE_ROOT}"
exit ${rc}
