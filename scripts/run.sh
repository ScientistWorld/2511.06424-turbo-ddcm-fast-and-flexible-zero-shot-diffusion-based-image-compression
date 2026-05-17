#!/bin/bash
# Full Kodak24 Turbo-DDCM corrected-transition reproduction job.
set -euo pipefail

cd /home/user

export PYTHONPATH="/home/user/method:/home/user/eval:${PYTHONPATH:-}"

echo "=== Turbo-DDCM corrected-transition full Kodak24 job ==="
date
python3 - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0))
PY

rm -rf /home/user/checkpoints/turbo_ddcm
bash scripts/method.sh \
    --output-dir /home/user/checkpoints/turbo_ddcm \
    --M 23 65 200
bash scripts/evaluate.sh \
    --manifest /home/user/checkpoints/turbo_ddcm/manifest.json \
    --output /home/user/scoring/scores.json
python3 validate.py --compare
date
