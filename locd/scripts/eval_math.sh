#!/bin/bash
# MATH evaluation on 9 sets:
#   sampling : temperature 1.0 / top_p 0.8 / top_k -1 / max_new_tokens 38912, non-thinking
#   avg@12   : aime24 aime25 hmmt25 hmmt_nov25 amo math500
#   avg@1    : indomain minerva olympiadbench
#   steps    : 20 40 60 80 100 (report the last step)
#
# Usage:
#   EXP=locd-math-s1 bash eval_math.sh
#   EXP=locd-math-s1 STEPS="100" bash eval_math.sh
#   EVAL_BASE=1 EXP= bash eval_math.sh                        # base model
# Results: $LOCD_OUT_DIR/eval/<EXP>/eval_<set>_step<N>.json
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "${SCRIPT_DIR}/env.sh"
: "${EXP?EXP required (empty with EVAL_BASE=1 for the base model)}"
export STEPS="${STEPS:-20 40 60 80 100}"
rc=0
KEEP_MERGED=1 VAL_N=12 DATASETS="aime24 aime25 hmmt25 hmmt_nov25 amo math500" \
    bash "${SCRIPT_DIR}/run_eval.sh" || rc=1
KEEP_MERGED=0 VAL_N=1 DATASETS="indomain minerva olympiadbench" \
    bash "${SCRIPT_DIR}/run_eval.sh" || rc=1
[ -n "${EXP}" ] && rm -rf "${MERGE_ROOT:-${LOCD_OUT_DIR}/_merged/${EXP}}"
echo "[eval_math] done rc=${rc}"
exit ${rc}
