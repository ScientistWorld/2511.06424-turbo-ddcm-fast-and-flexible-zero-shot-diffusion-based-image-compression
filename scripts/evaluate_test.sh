#!/bin/bash
# Hidden-test evaluation. Runs every codec on disk (scripts/codec.sh, plus any
# scripts/codec_<name>.sh) through the fixed protocol in eval/test/ and writes
# scoring/scores_test.json. No arguments needed.
set -euo pipefail
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WS"
exec python3 -u eval/test/evaluate.py "$@"
