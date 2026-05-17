#!/bin/bash
# Run the paper's proposed Turbo-DDCM method and write reusable artifacts.
set -euo pipefail

cd /home/user

OUTPUT_DIR="/home/user/checkpoints/turbo_ddcm"
DATASET="/home/user/data/kodak24"
M_VALUES=(23 65 200)
MAX_IMAGES=""
RESUME=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --output-dir) OUTPUT_DIR="$2"; shift 2;;
        --dataset) DATASET="$2"; shift 2;;
        --max-images) MAX_IMAGES="--max-images $2"; shift 2;;
        --resume) RESUME="--resume"; shift;;
        --M) shift; M_VALUES=(); while [[ $# -gt 0 && "$1" != --* ]]; do M_VALUES+=("$1"); shift; done;;
        *) echo "Unknown option: $1"; exit 1;;
    esac
done

export PYTHONPATH=/home/user/pkgs/lib/python3.12/site-packages:/home/user/method:$PYTHONPATH

python3 -u /home/user/method/turbo_ddcm.py \
    --dataset "$DATASET" \
    --output-dir "$OUTPUT_DIR" \
    --M "${M_VALUES[@]}" \
    $MAX_IMAGES \
    $RESUME
