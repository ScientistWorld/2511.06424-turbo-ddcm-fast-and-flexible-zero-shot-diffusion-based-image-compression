#!/bin/bash
# Evaluate saved candidate artifacts on the visible train slice. This mirrors
# scripts/evaluate.sh: it reads a method-produced manifest and writes scores.
set -euo pipefail

cd /home/user

MANIFEST="/home/user/checkpoints/turbo_ddcm/manifest.json"
OUTPUT="/home/user/scoring/scores_train.json"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --manifest) MANIFEST="$2"; shift 2;;
        --output) OUTPUT="$2"; shift 2;;
        *) echo "Unknown option: $1"; exit 1;;
    esac
done

if [[ ! -f "$MANIFEST" && "$MANIFEST" == "/home/user/checkpoints/turbo_ddcm/manifest.json" ]]; then
    if [[ -f "/home/user/checkpoints/turbo_ddcm_full/manifest.json" ]]; then
        MANIFEST="/home/user/checkpoints/turbo_ddcm_full/manifest.json"
    fi
fi

if [[ ! -f "$MANIFEST" ]]; then
    echo "Manifest not found: $MANIFEST" >&2
    echo "Run scripts/method.sh first or pass --manifest /path/to/manifest.json" >&2
    exit 1
fi

export PYTHONPATH="/home/user/eval/train:${PYTHONPATH:-}"

python3 /home/user/eval/train/evaluate.py \
    --manifest "$MANIFEST" \
    --output "$OUTPUT"
