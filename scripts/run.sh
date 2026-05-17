#!/bin/bash
# GPU smoke run after fixing non-finite VAE residuals in Turbo-DDCM.
set -euo pipefail

cd /home/user

export LD_LIBRARY_PATH="/home/user/pkgs/lib/python3.12/site-packages/nvidia/cublas/lib:/home/user/pkgs/lib/python3.12/site-packages/nvidia/cudnn/lib:/home/user/pkgs/lib/python3.12/site-packages/nvidia/nccl/lib:/home/user/pkgs/lib/python3.12/site-packages/nvidia/cuda_runtime/lib:/home/user/pkgs/lib/python3.12/site-packages/nvidia/cuda_nvrtc/lib:/home/user/pkgs/lib/python3.12/site-packages/nvidia/cusolver/lib:/home/user/pkgs/lib/python3.12/site-packages/nvidia/cusparse/lib:/home/user/pkgs/lib/python3.12/site-packages/nvidia/cuda_cupti/lib:/home/user/pkgs/lib/python3.12/site-packages/nvidia/curand/lib:/home/user/pkgs/lib/python3.12/site-packages/nvidia/cufft/lib:/home/user/pkgs/lib/python3.12/site-packages/nvidia/nvjitlink/lib:$LD_LIBRARY_PATH"
export PYTHONPATH=/home/user/pkgs/lib/python3.12/site-packages:/home/user/method:/home/user/eval:$PYTHONPATH

echo "=== Turbo-DDCM corrected smoke job ==="
date
python3 - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0))
PY

rm -rf /home/user/checkpoints/turbo_ddcm_smoke

bash scripts/method.sh \
    --output-dir /home/user/checkpoints/turbo_ddcm_smoke \
    --M 23 200 \
    --max-images 1

bash scripts/evaluate.sh \
    --manifest /home/user/checkpoints/turbo_ddcm_smoke/manifest.json \
    --output /home/user/scoring/scores.json

python3 validate.py --compare
date
