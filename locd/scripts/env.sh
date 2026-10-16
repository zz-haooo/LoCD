#!/bin/bash
# Site configuration for every bash entry -- the bash twin of locd/paths.py.
# Source it first:   source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
#
# Resolution order for each variable (same as paths.py):
#   1. already set in the environment        -> kept
#   2. set in <repo>/local.env (git-ignored)  -> used
#   3. default below (repo-relative workspace)
# local.env.example lists every variable. Idempotent: safe to source twice.

LOCD_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export LOCD_ROOT

_locd_local_env="${LOCD_LOCAL_ENV:-${LOCD_ROOT}/local.env}"
if [ -f "${_locd_local_env}" ]; then
    while IFS= read -r _line || [ -n "${_line}" ]; do
        _line="${_line#"${_line%%[![:space:]]*}"}"
        case "${_line}" in ""|\#*) continue ;; esac
        _line="${_line#export }"
        _key="${_line%%=*}"
        _val="${_line#*=}"
        _val="${_val%\"}"; _val="${_val#\"}"; _val="${_val%\'}"; _val="${_val#\'}"
        [[ "${_key}" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
        if [ -z "${!_key:-}" ]; then
            export "${_key}=${_val}"
        fi
    done < "${_locd_local_env}"
    unset _line _key _val
fi
unset _locd_local_env

export LOCD_WORKSPACE="${LOCD_WORKSPACE:-${LOCD_ROOT}/workspace}"
export LOCD_DATA_DIR="${LOCD_DATA_DIR:-${LOCD_WORKSPACE}/data}"
export LOCD_OUT_DIR="${LOCD_OUT_DIR:-${LOCD_WORKSPACE}/runs}"
export LOCD_LOG_DIR="${LOCD_LOG_DIR:-${LOCD_WORKSPACE}/logs}"
export LOCD_MODELS_DIR="${LOCD_MODELS_DIR:-${LOCD_WORKSPACE}/models}"
export LOCD_MODEL="${LOCD_MODEL:-${LOCD_MODELS_DIR}/Qwen3-8B}"
export LOCD_CODE_DATA_DIR="${LOCD_CODE_DATA_DIR:-${LOCD_WORKSPACE}/code}"
export LOCD_AGENT_DATA_DIR="${LOCD_AGENT_DATA_DIR:-${LOCD_WORKSPACE}/agent}"
export ALFWORLD_DATA="${ALFWORLD_DATA:-${LOCD_WORKSPACE}/alfworld_data}"
export LOCD_WEBSHOP_ENV="${LOCD_WEBSHOP_ENV:-${LOCD_WORKSPACE}/envs/serl-webshop}"
export HF_HOME="${HF_HOME:-${LOCD_WORKSPACE}/hf_cache}"
# LOCD_CONDA_ENV: optional. When set, its bin/ is put first on PATH (common.sh);
# when unset, whatever python3 is on PATH is used.
