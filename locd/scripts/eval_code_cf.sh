#!/bin/bash
# CODE evaluation on CF-422: avg@12, temperature 0.7, top_p 0.95, non-thinking.
#
#   max_tokens 16384 (max_model_len 20480) -> eval/<EXP>
# Steps 20..100, report the last step.
#
# Usage:
#   EXP=locd-code-s1 bash eval_code_cf.sh
#   EVAL_BASE=1 EXP= bash eval_code_cf.sh                     # base model
# Results: $LOCD_OUT_DIR/eval/<EXP>/eval_cf422_step<N>.json
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "${SCRIPT_DIR}/env.sh"
: "${EXP?EXP required (empty with EVAL_BASE=1 for the base model)}"
R="${LOCD_OUT_DIR}"
TAG="${EXP:-code-base}"
export STEPS="${STEPS:-20 40 60 80 100}" EVAL_WORKERS="${EVAL_WORKERS:-128}"
rc=0
KEEP_MERGED=0 EVAL_MAX_TOKENS=16384 EVAL_MAX_MODEL_LEN=20480 EVAL_DIR="${R}/eval/${TAG}" \
    bash "${SCRIPT_DIR}/run_eval_code.sh" || rc=1
[ -n "${EXP}" ] && rm -rf "${R}/_merged/${EXP}"
# run_eval_code.sh can exit non-zero with every cell produced: trust artifacts.
miss=0
dirs="${TAG}"
if [ "${EVAL_BASE:-0}" = "1" ] && [ -z "${EXP}" ]; then
    for d in ${dirs}; do [ -f "${R}/eval/${d}/eval_cf422_base.json" ] || { echo "missing ${d} base"; miss=$((miss+1)); }; done
else
    for st in ${STEPS}; do
        for d in ${dirs}; do
            [ -f "${R}/eval/${d}/eval_cf422_step${st}.json" ] || { echo "missing ${d} step${st}"; miss=$((miss+1)); }
        done
    done
fi
echo "[eval_code_cf] missing=${miss} rc=${rc}"
[ "${miss}" -eq 0 ]
