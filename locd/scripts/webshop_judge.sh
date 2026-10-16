#!/bin/bash
# ============================================================================
# WebShop judge service: start-if-absent + wait-until-ready. SOURCE this file,
# then call `ensure_webshop_judge`. Shared by the training entry
# (launch.py) and the evaluation entry (eval_webshop_ep.sh) so both
# talk to the same simulator build.
#
# The service (locd.data.webshop_judge_service) runs under the
# serl-webshop conda env (pyserini + JVM + spacy-lg), NOT the training env. It
# listens on 127.0.0.1:$WEBSHOP_JUDGE_PORT. Keep the default port: under a
# pre-started ray the TaskRunner actor does not inherit the driver's env, so
# the in-trainer client can only reach the default 19876.
#
# Env:
#   WEBSHOP_JUDGE_PORT     (default 19876)
#   WEBSHOP_JUDGE_WORKERS  (default 8; simulator processes, CPU only)
#   LOCD_WEBSHOP_ENV, LOCD_LOG_DIR   (resolved by env.sh / local.env)
# Sets WEBSHOP_JUDGE_STARTED=1 when this call launched the service (so the
# caller may stop it with `stop_webshop_judge` when it is done).
# ============================================================================

_webshop_judge_alive() {
    python3 - "${WEBSHOP_JUDGE_PORT}" <<'PYEOF'
import socket, sys
try:
    s = socket.create_connection(("127.0.0.1", int(sys.argv[1])), timeout=3)
    s.sendall(b'{"jobs": []}\n')
    sys.exit(0 if s.recv(100) else 1)
except OSError:
    sys.exit(1)
PYEOF
}

ensure_webshop_judge() {
    export WEBSHOP_JUDGE_PORT="${WEBSHOP_JUDGE_PORT:-19876}"
    export WEBSHOP_JUDGE_WORKERS="${WEBSHOP_JUDGE_WORKERS:-8}"
    # shellcheck source=env.sh
    source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
    local ws_env="${LOCD_WEBSHOP_ENV}"
    local log_dir="${LOCD_LOG_DIR}"
    local repo="${LOCD_ROOT}"
    WEBSHOP_JUDGE_STARTED=0
    if ! _webshop_judge_alive; then
        echo "[webshop_judge] starting judge service on port ${WEBSHOP_JUDGE_PORT} ..."
        mkdir -p "${log_dir}"
        nohup env JAVA_HOME="${LOCD_WEBSHOP_JAVA_HOME:-${ws_env}/lib/jvm}" PYTHONPATH="${repo}" \
            "${ws_env}/bin/python" -m locd.data.webshop_judge_service \
            --port "${WEBSHOP_JUDGE_PORT}" --workers "${WEBSHOP_JUDGE_WORKERS}" \
            > "${log_dir}/webshop_judge_${WEBSHOP_JUDGE_PORT}.log" 2>&1 &
        echo $! > "/tmp/webshop_judge_${WEBSHOP_JUDGE_PORT}.pid"
        WEBSHOP_JUDGE_STARTED=1
    fi
    local i
    for i in $(seq 1 90); do
        if _webshop_judge_alive; then
            echo "[webshop_judge] ready on port ${WEBSHOP_JUDGE_PORT}"
            return 0
        fi
        sleep 5
    done
    echo "[webshop_judge] ABORT: judge service not ready after 7.5 min" >&2
    return 1
}

stop_webshop_judge() {
    local pidf="/tmp/webshop_judge_${WEBSHOP_JUDGE_PORT:-19876}.pid"
    if [ "${WEBSHOP_JUDGE_STARTED:-0}" = "1" ] && [ -f "${pidf}" ]; then
        kill "$(cat "${pidf}")" 2>/dev/null || true
        rm -f "${pidf}"
    fi
}
