#!/bin/bash
# Visible (train-slice) evaluation with the same protocol as the hidden test:
# runs every codec on disk (scripts/codec.sh, plus any scripts/codec_<name>.sh)
# on Kodak24 + data/div2k_dev and writes scoring/scores_train.json.
#   bash scripts/evaluate_train.sh [--codec PATH ...] [--output FILE] [--limit N]
set -euo pipefail
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WS"
exec python3 -u eval/train/evaluate.py "$@"
