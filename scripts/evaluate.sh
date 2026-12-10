#!/bin/bash
# Score the codec(s) on disk on the visible slice (alias of evaluate_train.sh).
set -euo pipefail
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$WS/scripts/evaluate_train.sh" "$@"
