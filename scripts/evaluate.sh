#!/bin/bash
# Evaluate saved candidate artifacts. This script is method-agnostic: it only
# calls eval/ code and reads a manifest plus reconstruction files.
set -euo pipefail

cd /home/user

MANIFEST="/home/user/checkpoints/turbo_ddcm/manifest.json"
OUTPUT="/home/user/scoring/scores.json"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --manifest) MANIFEST="$2"; shift 2;;
        --output) OUTPUT="$2"; shift 2;;
        *) echo "Unknown option: $1"; exit 1;;
    esac
done

if [[ ! -f "$MANIFEST" && "$MANIFEST" == "/home/user/checkpoints/turbo_ddcm/manifest.json" ]]; then
    # The packaged full Kodak24 sweep is stored here. A fresh reproduce run
    # writes checkpoints/turbo_ddcm/manifest.json, which remains preferred.
    if [[ -f "/home/user/checkpoints/turbo_ddcm_full/manifest.json" ]]; then
        MANIFEST="/home/user/checkpoints/turbo_ddcm_full/manifest.json"
    fi
fi

if [[ ! -f "$MANIFEST" ]]; then
    echo "Manifest not found: $MANIFEST" >&2
    echo "Run scripts/method.sh first or pass --manifest /path/to/manifest.json" >&2
    exit 1
fi

export PYTHONPATH=/home/user/pkgs/lib/python3.12/site-packages:/home/user/eval:$PYTHONPATH

python3 /home/user/eval/evaluate.py \
    --manifest "$MANIFEST" \
    --output "$OUTPUT"
