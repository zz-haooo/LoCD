#!/bin/bash
# WebShop episode evaluation of one training run (official split).
#
#   1. for each step in GRID: merge -> sanity check -> episode probe on dev
#      (goals 500..1499, N_GOALS stratified);
#   2. pick the dev-best step (first on ties);
#   3. evaluate all 500 test goals (0..499) once at that step.
# Sampling: T=0.7, top_p=0.95, 256 new tokens per step, max 10 steps, non-thinking.
# Metric: success = official reward >= 1.
#
# Usage:
#   EXP=locd-webshop-s1 bash eval_webshop_ep.sh
#   EXP=... GRID="40 80" bash eval_webshop_ep.sh
# Output: <runs>/eval/<EXP>/dev_step<S>.json, test_step<S>.json, best_step.txt
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"
# shellcheck source=webshop_judge.sh
source "${SCRIPT_DIR}/webshop_judge.sh"

EXP=${EXP:?EXP (run dir name under runs/) required}
GRID=${GRID:-"40 80 120 160 200 240"}
N_GOALS=${N_GOALS:-150}
TP=${TP:-8}
EXP_DIR=${EXP_DIR:-${OUT_DIR}/${EXP}}
EVAL_DIR=${EVAL_DIR:-${OUT_DIR}/eval/${EXP}}
MERGE_ROOT=${MERGE_ROOT:-${OUT_DIR}/_merged/${EXP}-wsep}
export TOKENIZERS_PARALLELISM=false
mkdir -p "${EVAL_DIR}"
cd "${LOCD_ROOT}"

ensure_webshop_judge || exit 1

merge_step() {   # $1 = step -> prints merged dir, or returns 1
    local st="$1" ckpt="${EXP_DIR}/global_step_$1/actor" m="${MERGE_ROOT}/step_$1"
    [ -d "${ckpt}" ] || { echo "[eval_ws] no checkpoint ${ckpt}" >&2; return 1; }
    if [ ! -f "${m}/config.json" ]; then
        echo "[eval_ws] merge step${st} -> ${m}" >&2
        mkdir -p "${m}"
        python3 "${LOCD_ROOT}/verl/scripts/model_merger.py" merge \
            --backend fsdp --local_dir "${ckpt}" --target_dir "${m}" >&2 || return 1
        python3 -m locd.runtime.merge_sanity "${m}" >&2 \
            || { echo "[eval_ws] step${st} merge FAILED sanity" >&2; return 1; }
    fi
    echo "${m}"
}

probe() {        # $1 = merged dir, $2 = split, $3 = n_goals (0 = all), $4 = out
    python3 -m locd.probes.webshop_episode_probe \
        --model "$1" --tasks off --split "$2" --n_goals "$3" --tp "${TP}" \
        --seed 1 --out "$4"
}

rate() { python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['success_rate'])" "$1"; }

best_step=""; best_acc=-1
for st in ${GRID}; do
    out="${EVAL_DIR}/dev_step${st}.json"
    if [ ! -f "${out}" ]; then
        m=$(merge_step "${st}") || continue
        probe "${m}" dev "${N_GOALS}" "${out}" || { echo "[eval_ws] dev step${st} FAILED"; continue; }
    fi
    acc=$(rate "${out}")
    echo "[eval_ws] ${EXP} dev@${st} success=${acc}"
    if python3 -c "import sys;sys.exit(0 if float(sys.argv[1])>float(sys.argv[2]) else 1)" "${acc}" "${best_acc}"; then
        best_acc=${acc}; best_step=${st}
    fi
done
[ -n "${best_step}" ] || { echo "[eval_ws] ABORT: no dev cell succeeded"; stop_webshop_judge; exit 1; }
echo "${best_step}" > "${EVAL_DIR}/best_step.txt"
echo "[eval_ws] ${EXP} dev-best step=${best_step} success=${best_acc}"

rc=0
tout="${EVAL_DIR}/test_step${best_step}.json"
if [ ! -f "${tout}" ]; then
    m=$(merge_step "${best_step}") && probe "${m}" test 0 "${tout}" || rc=1
fi
[ -f "${tout}" ] && echo "[eval_ws] ${EXP} TEST@${best_step} success=$(rate "${tout}")"

rm -rf "${MERGE_ROOT}"
stop_webshop_judge
exit ${rc}
