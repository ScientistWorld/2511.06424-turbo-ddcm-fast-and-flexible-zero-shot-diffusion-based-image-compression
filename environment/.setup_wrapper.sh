#!/bin/bash
# Wrapper for setup.sh — provides uv-based pip with timeout, retries, and
# proper UV_CACHE_DIR. setup.sh is exec'd so any failure propagates to caller.
set -euo pipefail

# Prevent host VIRTUAL_ENV from confusing uv inside the container.
unset VIRTUAL_ENV
export UV_SYSTEM_PYTHON=1 UV_BREAK_SYSTEM_PACKAGES=1
# Use uv from /opt/uv/bin (bind-mounted from host).
export PATH=/opt/uv/bin:$PATH
export UV_LINK_MODE=copy
# Kill individual HTTP requests after 2 min; individual pip operations after 3 min.
export UV_HTTP_TIMEOUT=120
# Use a writable cache dir.
export UV_CACHE_DIR=/tmp/uv_cache_$$
export UV_TOOL_DIR=/tmp/uv_tools_$$

# Run a command with a 3-min timeout; retry up to 2 times.
_timed_run() {
  local attempt
  for attempt in 1 2; do
    if timeout 180 "$@"; then return 0; fi
    echo "[wrapper] timed out (attempt $attempt/2), retrying..." >&2
  done
  echo "[wrapper] command failed after 2 attempts: $*" >&2
  return 1
}

# Redirect pip/pip3/uv to uv pip with timeout/retries.
# Strip --no-cache-dir flags since we control UV_CACHE_DIR explicitly.
_fast_pip() {
  local args=()
  for a in "$@"; do
    case "$a" in
      --no-cache-dir|--no-cache) continue ;;
    esac
    args+=("$a")
  done
  _timed_run /opt/uv/bin/uv pip "${args[@]}"
}
pip()  { _fast_pip "$@"; }
pip3() { _fast_pip "$@"; }
export -f _fast_pip pip pip3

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

# Execute setup.sh as the top-level process (not in a subshell).
# This ensures any error propagates to the scheduler via exit code.
# The setup.sh at this path is provided by the overlay.
exec /home/user/environment/setup.sh "$@"
