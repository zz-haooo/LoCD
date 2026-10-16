#!/bin/bash
# Process environment for the evaluation scripts (training: scripts/train.sh,
# which sets the same thing from locd/launch.py).
#     source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
export NCCL_TIMEOUT=36000
export TOKENIZERS_PARALLELISM=true
export HYDRA_FULL_ERROR=1
export PYTHONUNBUFFERED=1

# Site paths (local.env / environment), see env.sh and locd/paths.py.
# shellcheck source=env.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
# Pin the HF caches: under some job launchers $HOME is not writable.
export HF_MODULES_CACHE=${HF_MODULES_CACHE:-${HF_HOME}/modules}
export TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-${HF_HOME}/hub}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
mkdir -p "${HF_MODULES_CACHE}" 2>/dev/null || true

OUT_DIR=${LOCD_OUT_DIR}
MODEL_PATH=${MODEL_PATH:-${LOCD_MODEL}}
if [ -n "${LOCD_CONDA_ENV:-}" ]; then
    export PATH=${LOCD_CONDA_ENV}/bin:$PATH
fi
# The repo's own verl fork must shadow any installed verl.
export PYTHONPATH="${LOCD_ROOT}/verl:${LOCD_ROOT}:${PYTHONPATH:-}"
