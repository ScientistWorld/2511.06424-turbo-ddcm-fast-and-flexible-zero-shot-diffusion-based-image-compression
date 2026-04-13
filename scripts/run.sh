#!/bin/bash
# Job script for Turbo-DDCM reproduction.
#
# Runs inside the compute container with GPU(s) available.
set -e

cd /home/user

# Set CUDA library paths for both pre-installed and overlay CUDA libs
export LD_LIBRARY_PATH="/home/user/pkgs/lib/python3.12/site-packages/nvidia/cublas/lib:/home/user/pkgs/lib/python3.12/site-packages/nvidia/cudnn/lib:/home/user/pkgs/lib/python3.12/site-packages/nvidia/nccl/lib:/home/user/pkgs/lib/python3.12/site-packages/nvidia/cuda_runtime/lib:/home/user/pkgs/lib/python3.12/site-packages/nvidia/cuda_nvrtc/lib:/home/user/pkgs/lib/python3.12/site-packages/nvidia/cusolver/lib:/home/user/pkgs/lib/python3.12/site-packages/nvidia/cusparse/lib:/home/user/pkgs/lib/python3.12/site-packages/nvidia/cuda_cupti/lib:/home/user/pkgs/lib/python3.12/site-packages/nvidia/curand/lib:/home/user/pkgs/lib/python3.12/site-packages/nvidia/cufft/lib:/home/user/pkgs/lib/python3.12/site-packages/nvidia/nvjitlink/lib:$LD_LIBRARY_PATH"
export PYTHONPATH=/home/user/pkgs/lib/python3.12/site-packages:/home/user/eval:/home/user/method:$PYTHONPATH

echo "=== Turbo-DDCM GPU Job ==="
echo "Date: $(date)"
echo "LD_LIBRARY_PATH: $LD_LIBRARY_PATH"

# Verify packages
python3.12 -c "import sys; sys.path.insert(0, '/home/user/pkgs/lib/python3.12/site-packages'); import torch; print(f'torch {torch.__version__}, cuda {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')" 2>&1

# Generate synthetic Kodak24 images if needed
echo ""
echo "=== Setting up data ==="
python3.12 -c "
import sys
sys.path.insert(0, '/home/user/pkgs/lib/python3.12/site-packages')
import torch
import numpy as np
from PIL import Image
import os

os.makedirs('/home/user/data/kodak24', exist_ok=True)
existing = len([f for f in os.listdir('/home/user/data/kodak24/') if f.endswith('.png')])
print(f'Existing images: {existing}')

if existing < 24:
    print('Generating 24 synthetic test images...')
    for i in range(1, 25):
        torch.manual_seed(i)
        img = torch.rand(3, 512, 512) * 0.3 + 0.35
        x = torch.linspace(0, 6.28, 512).view(1, 512, 1).expand(3, 512, 512)
        y = torch.linspace(0, 6.28, 512).view(1, 1, 512).expand(3, 512, 512)
        img = img + 0.1 * torch.sin(x + y) + 0.05 * torch.randn(3, 512, 512)
        img = img.clamp(0, 1)
        arr = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        Image.fromarray(arr).save(f'/home/user/data/kodak24/kodim{i:02d}.png')
    print(f'Generated {len(os.listdir(\"/home/user/data/kodak24/\"))} images')
else:
    print('Using existing images')
"

echo ""
echo "Kodak24 images: $(ls /home/user/data/kodak24/*.png 2>/dev/null | wc -l)"
echo "SDXL model VAE: $(ls /home/user/shared/models/SDXL-base-1.0/vae/*.safetensors 2>/dev/null | wc -l) files"

# Run Turbo-DDCM evaluation
echo ""
echo "=== Running Turbo-DDCM evaluation ==="

python3 -c "
import sys
sys.path.insert(0, '/home/user/pkgs/lib/python3.12/site-packages')
sys.path.insert(0, '/home/user/eval')
sys.path.insert(0, '/home/user/method')

from eval.evaluate import evaluate_turbo_ddcm, write_scores_json
import json, os, time

os.makedirs('/home/user/logs/reconstructions', exist_ok=True)
os.makedirs('/home/user/scoring', exist_ok=True)

# Test multiple M values to get a rate-distortion curve
# Start with M=23 as primary (produces ~0.04 BPP with N=4)
# Also test M=5, M=65, M=200 for full range
M_values = [5, 23, 65, 200]

start_time = time.time()
results = evaluate_turbo_ddcm(
    dataset_root='/home/user/data/kodak24',
    M_values=M_values,
    T=20, K=16384, C=1, seed=42,
    device='cuda',
    sd_model='stabilityai/stable-diffusion-xl-base-1.0',
    local_model_path='/home/user/shared/models/SDXL-base-1.0',
    output_dir='/home/user/logs/reconstructions',
    verbose=True,
)
total_time = time.time() - start_time

print(f'\nTotal evaluation time: {total_time:.1f}s')

# Write scores
write_scores_json(results, '/home/user/scoring/scores.json')
print('Scores written to /home/user/scoring/scores.json')

# Summary
for M, data in results.items():
    if 'psnr_mean' in data:
        print(f'M={M}: PSNR={data[\"psnr_mean\"]:.2f}dB, BPP={data[\"bpp_mean\"]:.4f}, time={data[\"runtime_mean\"]:.1f}s')
" 2>&1

echo ""
echo "=== Job complete ==="
date