#!/bin/bash
set -euo pipefail
# Prevent host VIRTUAL_ENV from confusing uv inside the container.
unset VIRTUAL_ENV
# Use /tmp for all caches and temp files — scratch fs may not be mounted
# or may be read-only inside the container.
export TMPDIR=/tmp
export UV_CACHE_DIR=/tmp/uv_cache
export UV_TOOL_DIR=/tmp/uv_tools
export UV_LINK_MODE=copy
export UV_HTTP_TIMEOUT=300
export UV_SYSTEM_PYTHON=1
export UV_BREAK_SYSTEM_PACKAGES=1
export PIP_DISABLE_PIP_VERSION_CHECK=1
# Use uv from /opt/uv/bin (bind-mounted from host).
export PATH=/opt/uv/bin:$PATH
# Kill hung downloads after 5 min so uv retries instead of blocking.
_timed_run() {
  local attempt
  for attempt in 1 2 3; do
    if timeout 600 "$@"; then return 0; fi
    echo "[swarm] command timed out or failed (attempt $attempt/3), retrying..." >&2
  done
  echo "[swarm] command failed after 3 attempts: $*" >&2
  return 1
}
# Redirect pip/pip3/pip3.X to uv pip (--no-cache-dir avoids all cache writes).
_fast_pip() {
  local args=()
  for a in "$@"; do
    case "$a" in
      --no-cache-dir|--no-cache) continue ;;
    esac
    args+=("$a")
  done
  _timed_run /opt/uv/bin/uv pip install --no-cache-dir "${args[@]}"
}
pip()  { _fast_pip "$@"; }
pip3() { _fast_pip "$@"; }
export -f _timed_run _fast_pip pip pip3
# Intercept direct uv calls.
uv() {
  local args=()
  for a in "$@"; do
    case "$a" in
      --no-cache-dir|--no-cache) continue ;;
    esac
    args+=("$a")
  done
  _timed_run /opt/uv/bin/uv "${args[@]}"
}
export -f uv
python3() {
  if [ "${1:-}" = "-m" ] && [ "${2:-}" = "pip" ]; then
    shift 2
    _fast_pip "$@"
  else
    command python3 "$@"
  fi
}
export -f python3
# Source setup.sh from workspace (bind-mounted), then overlay fallback.
if [ -f /home/user/environment/setup.sh ]; then
    source /home/user/environment/setup.sh
elif [ -f /scratch/projects/researchgym/workspaces/workspaces/2511.06424/environment/setup.sh ]; then
    source /scratch/projects/researchgym/workspaces/workspaces/2511.06424/environment/setup.sh
else
    echo "[setup] setup.sh not found, assuming packages pre-installed" >&2
    exit 0
fi
