#!/bin/bash
# Score the simple baselines with the gym protocol on the visible slice:
#   gray  - 0-byte codec, decoder outputs mid-gray
#   webp  - downsample + WebP at the largest size fitting the budget
# Outputs: scoring/baseline_<name>_train.json
set -euo pipefail
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WS"
for b in gray webp; do
    python3 -u eval/train/evaluate.py --codec "baseline/codec_${b}.sh" --output "scoring/baseline_${b}_train.json"
done
