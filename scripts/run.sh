#!/bin/bash
# CPU packaging and evaluation smoke test.
set -euo pipefail

cd /home/user

export PYTHONPATH="/home/user/method:/home/user/eval:${PYTHONPATH:-}"

echo "=== Turbo-DDCM packaging/evaluation smoke test ==="
date
python3 - <<'PY'
import diffusers
import numpy
import torch
import transformers

print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("numpy", numpy.__version__)
print("diffusers", diffusers.__version__)
print("transformers", transformers.__version__)
PY

bash scripts/evaluate.sh \
    --manifest /home/user/checkpoints/turbo_ddcm/manifest.json \
    --output /home/user/scoring/scores.json
python3 validate.py --compare
date
