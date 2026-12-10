#!/bin/bash
# Baseline codec (gray) with the gym's codec interface; see baseline/classical_codec.py.
# Score it with: python3 eval/train/evaluate.py --codec baseline/codec_gray.sh --output <file>
set -euo pipefail
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 -u "$WS/baseline/classical_codec.py" gray "$@"
