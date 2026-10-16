#!/bin/bash
# CODE evaluation on LiveCodeBench v6 (175 problems) with the vendored runner
# (third_party/livecodebench). Protocol:
#   n=12 / temperature 0.7 / top_p 1.0 / max_tokens 16384 / timeout 60 s,
#   prompt style "Qwen3-4B-NonThinking", one GPU per checkpoint, metric pass@1.
#
# Setup:  python -m locd.data.livecodebench download
# The prompt style loads the Qwen/Qwen3-4B tokenizer (chat template only);
# have it in $HF_HOME or run once with HF_HUB_OFFLINE=0.
#
# Usage:
#   EXP=locd-code-s1 bash eval_code_lcb.sh
#   EXP=locd-code-s1 STEPS="100" bash eval_code_lcb.sh
#   EVAL_BASE=1 EXP= bash eval_code_lcb.sh                    # base model
# Results: $LOCD_OUT_DIR/eval/lcb/lcb_outputs/<EXP>-s<step>/  (completed cells skipped)
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"
: "${EXP?EXP required (empty with EVAL_BASE=1 for the base model)}"

LCB_ROOT="${LOCD_ROOT}/third_party/livecodebench"
LCB_DIR="${LCB_EVAL_DIR:-${OUT_DIR}/eval/lcb}"
MERGE_ROOT="${MERGE_ROOT:-${OUT_DIR}/_merged/lcb}"
STEPS="${STEPS:-20 40 60 80 100}"
EVAL_BASE="${EVAL_BASE:-0}"
BASE_MODEL="${BASE_MODEL:-${MODEL_PATH}}"
MAX_PARALLEL="${MAX_PARALLEL:-2}"   # concurrent vLLM engines (host RAM peak)
NGPU="${NGPU:-8}"
LCB_N=12; LCB_T=0.7
RESULT_NAME="Scenario.codegeneration_${LCB_N}_${LCB_T}_eval_all.json"

# Some launchers inject VLLM_USE_MODELSCOPE=1, which breaks the tokenizer lookup.
unset VLLM_USE_MODELSCOPE
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${HF_HOME}/xdg}"
mkdir -p "${XDG_CACHE_HOME}" "${LCB_DIR}" 2>/dev/null || true
# Fail early if the tokenizer for the prompt style is missing.
[ -w "${XDG_CACHE_HOME}" ] || {
    echo "[ABORT] XDG_CACHE_HOME=${XDG_CACHE_HOME} is not writable (HF_HOME=${HF_HOME}); set HF_HOME / XDG_CACHE_HOME to a writable dir" >&2; exit 1; }
python3 -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('Qwen/Qwen3-4B')" >/dev/null 2>&1 || {
    echo "[ABORT] tokenizer Qwen/Qwen3-4B not found under HF_HOME=${HF_HOME}; download it once with HF_HUB_OFFLINE=0" >&2; exit 1; }

# Require the patched runner (see third_party/livecodebench/PATCHES.diff).
for f in testing_util.py compute_code_generation_metrics.py utils_execute.py; do
    grep -q "opsd hardening" "${LCB_ROOT}/lcb_runner/evaluation/${f}" || {
        echo "[ABORT] ${f} is not the hardened judge (third_party/livecodebench/PATCHES.diff)" >&2; exit 1; }
done
python3 -m locd.data.livecodebench verify || {
    echo "[ABORT] LCB problem file missing/changed: python -m locd.data.livecodebench download" >&2; exit 1; }

run_lcb() {   # $1 = model dir (basename = LABEL), $2 = gpu
    ( cd "${LCB_DIR}" && CUDA_VISIBLE_DEVICES="$2" PYTHONPATH="${LCB_ROOT}" \
        python3 -m lcb_runner.runner.main \
            --model Qwen3-4B-NonThinking \
            --local_model_path "$1" \
            --trust_remote_code \
            --scenario codegeneration \
            --release_version v6 \
            --tensor_parallel_size 1 \
            --use_cache \
            --n "${LCB_N}" \
            --temperature "${LCB_T}" \
            --max_tokens 16384 \
            --custom_output_save_name Qwen3-4B-NonThinking \
            --top_p 1.0 \
            --timeout 60 \
            --evaluate --continue_existing --continue_existing_with_eval )
}

LABELS=()
gpu=0
launch() {    # $1 = model dir
    local label; label="$(basename "$1")"
    LABELS+=("${label}")
    while [ "$(jobs -rp | wc -l)" -ge "${MAX_PARALLEL}" ]; do wait -n || true; done
    echo "[lcb] launching ${label} on gpu${gpu}"
    run_lcb "$1" "${gpu}" &
    gpu=$(( (gpu + 1) % NGPU ))
    sleep "${LCB_STAGGER_S:-60}"   # stagger engine inits
}

if [ "${EVAL_BASE}" = "1" ]; then
    if [ -f "${LCB_DIR}/lcb_outputs/$(basename "${BASE_MODEL}")/${RESULT_NAME}" ]; then
        echo "[skip] base evaluated"; LABELS+=("$(basename "${BASE_MODEL}")")
    else
        launch "${BASE_MODEL}"
    fi
fi

if [ -n "${EXP}" ]; then
    EXP_DIR="${EXP_DIR:-${OUT_DIR}/${EXP}}"
    [ -d "${EXP_DIR}" ] || { echo "[ABORT] no such experiment dir: ${EXP_DIR}" >&2; exit 1; }
    for st in ${STEPS}; do
        label="${EXP}-s${st}"
        if [ -f "${LCB_DIR}/lcb_outputs/${label}/${RESULT_NAME}" ]; then
            echo "[skip] ${label} evaluated"; LABELS+=("${label}"); continue
        fi
        ckpt="${EXP_DIR}/global_step_${st}/actor"
        [ -d "${ckpt}" ] || { echo "[skip] no ckpt: ${ckpt}"; continue; }
        merged="${MERGE_ROOT}/${label}"
        if [ ! -f "${merged}/config.json" ]; then
            echo "[lcb] merging ${label}"
            python3 "${LOCD_ROOT}/verl/scripts/model_merger.py" merge --backend fsdp \
                --local_dir "${ckpt}" --target_dir "${merged}" \
                || { echo "!! merge FAILED ${label}"; LABELS+=("${label}"); continue; }
        fi
        launch "${merged}"
    done
fi

while [ "$(jobs -rp | wc -l)" -gt 0 ]; do
    echo "[lcb] waiting: $(jobs -rp | wc -l) cell(s) running ($(date +%H:%M:%S))"
    wait -n || true
done

# a cell without eval_all is a failure; merged weights of finished cells are dropped
missing=0
for label in "${LABELS[@]}"; do
    out="${LCB_DIR}/lcb_outputs/${label}/${RESULT_NAME}"
    if [ -f "${out}" ]; then
        [ -d "${MERGE_ROOT}/${label}" ] && rm -rf "${MERGE_ROOT:?}/${label}"
    else
        echo "missing ${label}"; missing=$((missing+1))
    fi
done
echo "[eval_code_lcb] cells=${#LABELS[@]} missing=${missing}"
[ "${missing}" -eq 0 ]
