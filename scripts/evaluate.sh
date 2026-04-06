#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# Do NOT import from method/ — evaluate.sh must work even when the
# paper's method code is hidden from a scientist agent.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json.
#
# Usage:
#   ./evaluate.sh [options]
#
# Options:
#   --M values    Space-separated M values (default: 5 23 65 200)
#   --dataset     Path to Kodak24 dataset (default: /home/user/data/kodak24)
#   --output      Output JSON path (default: /home/user/scoring/scores.json)
#   --model       Model to use: sdxl (default) or sd21

set -e

cd /home/user

# Parse arguments
DATASET="/home/user/data/kodak24"
OUTPUT="/home/user/scoring/scores.json"
MODEL="sdxl"
M_VALUES="5 23 65 200"

while [[ $# -gt 0 ]]; do
    case $1 in
        --M) M_VALUES="$2"; shift 2;;
        --dataset) DATASET="$2"; shift 2;;
        --output) OUTPUT="$2"; shift 2;;
        --model) MODEL="$2"; shift 2;;
        *) echo "Unknown option: $1"; exit 1;;
    esac
done

echo "=== Evaluating Turbo-DDCM ==="
echo "Dataset: $DATASET"
echo "M values: $M_VALUES"
echo "Output: $OUTPUT"
echo "Model: $MODEL"

export PYTHONPATH=/home/user/pkgs/lib/python3.12/site-packages:/home/user/eval:/home/user/method

python3 -c "
import sys
sys.path.insert(0, '/home/user/pkgs/lib/python3.12/site-packages')
sys.path.insert(0, '/home/user/eval')
sys.path.insert(0, '/home/user/method')

from eval.evaluate import evaluate_turbo_ddcm, write_scores_json
import json, os

M_list = [$M_VALUES]

if '$MODEL' == 'sdxl':
    sd_model = 'stabilityai/stable-diffusion-xl-base-1.0'
    local_path = '/home/user/shared/models/SDXL-base-1.0'
else:
    sd_model = 'stabilityai/stable-diffusion-2-1-base'
    local_path = None

os.makedirs(os.path.dirname('$OUTPUT'), exist_ok=True)
os.makedirs('/home/user/logs/reconstructions', exist_ok=True)

results = evaluate_turbo_ddcm(
    dataset_root='$DATASET',
    M_values=M_list,
    T=20, K=16384, C=1, seed=42,
    device='cuda',
    sd_model=sd_model,
    local_model_path=local_path,
    output_dir='/home/user/logs/reconstructions',
    verbose=True,
)

write_scores_json(results, '$OUTPUT')
print(json.dumps(results, indent=2))
"

echo "=== Evaluation complete ==="
