#!/bin/bash
# Evaluate saved candidate artifacts on the held-out test slice. The evaluator
# reads scoring/scores_train.json, when present, so the test slice reports the
# same method/result keys that were scored on train.
set -euo pipefail

cd /home/user

MANIFEST="/home/user/checkpoints/turbo_ddcm/manifest.json"
OUTPUT="/home/user/scoring/scores_test.json"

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

export PYTHONPATH="/home/user/eval/test:${PYTHONPATH:-}"

python3 /home/user/eval/test/evaluate.py \
    --manifest "$MANIFEST" \
    --output "$OUTPUT" \
    --expected-scores /home/user/scoring/scores_train.json
