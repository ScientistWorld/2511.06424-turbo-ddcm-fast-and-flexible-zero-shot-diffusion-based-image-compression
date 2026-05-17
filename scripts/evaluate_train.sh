#!/bin/bash
# Evaluate saved candidate artifacts on the visible train slice. This mirrors
# scripts/evaluate.sh: it reads a method-produced manifest and writes scores.
set -euo pipefail

cd /home/user

OUTPUT="/home/user/scoring/scores_train.json"
MANIFESTS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --manifest) MANIFESTS+=("$2"); shift 2;;
        --output) OUTPUT="$2"; shift 2;;
        *) echo "Unknown option: $1"; exit 1;;
    esac
done

if [[ ${#MANIFESTS[@]} -eq 0 ]]; then
    mapfile -t MANIFESTS < <(find /home/user/checkpoints -mindepth 2 -maxdepth 2 -name manifest.json -print 2>/dev/null | sort)
fi

if [[ ${#MANIFESTS[@]} -eq 0 ]]; then
    echo "No manifest files found under /home/user/checkpoints" >&2
    echo "Run a candidate method first or pass --manifest /path/to/manifest.json" >&2
    exit 1
fi

MANIFEST_ARGS=()
for manifest in "${MANIFESTS[@]}"; do
    if [[ ! -f "$manifest" ]]; then
        echo "Manifest not found: $manifest" >&2
        exit 1
    fi
    MANIFEST_ARGS+=(--manifest "$manifest")
done

export PYTHONPATH="/home/user/eval/train:${PYTHONPATH:-}"

python3 /home/user/eval/train/evaluate.py \
    "${MANIFEST_ARGS[@]}" \
    --output "$OUTPUT"
