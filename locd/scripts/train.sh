#!/bin/bash
# Train one setting. Every setting is one file under configs/:
#
#   bash locd/scripts/train.sh configs/math.yaml
#   bash locd/scripts/train.sh configs/webshop.yaml --seed 2
#   bash locd/scripts/train.sh configs/code.yaml --dry-run
#   bash locd/scripts/train.sh configs/math.yaml trainer.total_training_steps=200
#
# Site paths come from local.env / the environment (env.sh); everything that
# defines the run comes from the YAML (see locd/launch.py).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "${SCRIPT_DIR}/env.sh"
if [ -n "${LOCD_CONDA_ENV:-}" ]; then
    export PATH="${LOCD_CONDA_ENV}/bin:${PATH}"
fi
# The repo's own verl fork must shadow any installed verl.
export PYTHONPATH="${LOCD_ROOT}/verl:${LOCD_ROOT}:${PYTHONPATH:-}"
exec python3 -m locd.launch "$@"
