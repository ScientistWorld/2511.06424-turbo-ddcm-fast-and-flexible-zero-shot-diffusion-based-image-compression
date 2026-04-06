#!/bin/bash
# Run the paper's proposed Turbo-DDCM method.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

export PYTHONPATH=/home/user/pkgs/lib/python3.12/site-packages:/home/user/method:/home/user/eval

echo "=== Running Turbo-DDCM ==="

python3 -c "
import sys
sys.path.insert(0, '/home/user/pkgs/lib/python3.12/site-packages')
sys.path.insert(0, '/home/user/method')
sys.path.insert(0, '/home/user/eval')

from eval.evaluate import evaluate_turbo_ddcm, write_scores_json
import json, os

os.makedirs('/home/user/logs/reconstructions', exist_ok=True)
os.makedirs('/home/user/scoring', exist_ok=True)

# Use SDXL-base-1.0 from shared models (SD 2.1 requires HF auth)
results = evaluate_turbo_ddcm(
    dataset_root='/home/user/data/kodak24',
    M_values=[5, 23, 65, 200],
    T=20, K=16384, C=1, seed=42,
    device='cuda',
    sd_model='stabilityai/stable-diffusion-xl-base-1.0',
    local_model_path='/home/user/shared/models/SDXL-base-1.0',
    output_dir='/home/user/logs/reconstructions',
)

write_scores_json(results, '/home/user/scoring/scores.json')
print(json.dumps(results, indent=2))
"

echo "=== Turbo-DDCM run complete ==="
