#!/bin/bash
# Self-contained wrapper: sets up UV pip env and execs setup.sh.
# Does NOT source setup.sh — execs it so failures propagate as exit codes.
set -euo pipefail

unset VIRTUAL_ENV
export UV_SYSTEM_PYTHON=1 UV_BREAK_SYSTEM_PACKAGES=1
export PATH=/opt/uv/bin:$PATH
export UV_LINK_MODE=copy
export UV_HTTP_TIMEOUT=300
# Use /tmp for cache — scratch may be read-only inside container.
export UV_CACHE_DIR=/tmp/uv_cache_$$
export UV_TOOL_DIR=/tmp/uv_tools_$$

# Provide pip/pip3/uv overrides that delegate to /opt/uv/bin/uv.
pip()  { /opt/uv/bin/uv pip install --no-cache-dir "$@"; }
pip3() { /opt/uv/bin/uv pip install --no-cache-dir "$@"; }
export -f pip pip3

uv() {
  local args=()
  for a in "$@"; do
    case "$a" in --no-cache-dir|--no-cache) continue ;; esac
    args+=("$a")
  done
  /opt/uv/bin/uv "${args[@]}"
}
export -f uv

python3() {
  if [ "${1:-}" = "-m" ] && [ "${2:-}" = "pip" ]; then
    shift 2
    /opt/uv/bin/uv pip install --no-cache-dir "$@"
  else
    command python3 "$@"
  fi
}
export -f python3

# Exec into setup.sh — any failure here propagates to the scheduler as exit code.
exec /home/user/environment/setup.sh "$@"
