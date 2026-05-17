#!/bin/bash
# Run baseline methods from the paper.
#
# Baseline: VAE-only pass (upper bound on quality, zero compression)
# This represents the distortion floor imposed by the SDXL VAE.
#
# Usage:
#   bash scripts/baseline.sh

set -e

cd /home/user

export PYTHONPATH=/home/user/pkgs/lib/python3.12/site-packages:/home/user/method

echo "=== Running Baselines ==="

python3 -c "
import sys
sys.path.insert(0, '/home/user/pkgs/lib/python3.12/site-packages')
sys.path.insert(0, '/home/user/method')

import torch
import json, os, time

from turbo_ddcm import TurboDDCMCompressor, TurboDDCMConfig, load_image

def compute_psnr(img1, img2):
    mse = torch.mean((img1 - img2) ** 2)
    if mse < 1e-10:
        return float('inf')
    return (20 * torch.log10(1.0 / torch.sqrt(mse))).item()

# Load dataset
from glob import glob
from pathlib import Path

dataset_root = '/home/user/data/kodak24'
images = sorted(glob(os.path.join(dataset_root, '*.png')))
print(f'Loaded {len(images)} images')

results = {}

# VAE-only baseline
print('=== VAE-only baseline ===')
psnr_values = []
for i, img_path in enumerate(images):
    img = load_image(img_path, 512).to('cuda')
    config = TurboDDCMConfig(T=1, K=1, seed=42)
    compressor = TurboDDCMCompressor(
        config,
        'stabilityai/stable-diffusion-xl-base-1.0',
        'cuda',
        local_model_path='/home/user/data/downloads/models/SDXL-base-1.0'
    )
    start = time.time()
    latent = compressor.encode_image_to_latent(img)
    recon = compressor.decode_latent_to_image(latent)
    elapsed = time.time() - start
    psnr = compute_psnr(img, recon)
    psnr_values.append(psnr)
    print(f'  [{i+1}/{len(images)}] {Path(img_path).stem}: PSNR={psnr:.2f}dB ({elapsed:.1f}s)')

results['vae_only'] = {
    'psnr_mean': sum(psnr_values) / len(psnr_values),
    'psnr_std': (sum((p - results['vae_only']['psnr_mean'])**2 for p in psnr_values) / len(psnr_values)) ** 0.5 if psnr_values else 0,
    'n_images': len(psnr_values),
}
mean_psnr = results['vae_only']['psnr_mean']
results['vae_only']['psnr_std'] = (sum((p - mean_psnr)**2 for p in psnr_values) / len(psnr_values)) ** 0.5

print(f'VAE-only: PSNR={mean_psnr:.2f}dB +/- {results[\"vae_only\"][\"psnr_std\"]:.2f}')

os.makedirs('/home/user/scoring', exist_ok=True)
with open('/home/user/scoring/scores.json', 'w') as f:
    json.dump({'kodak24_baseline': results}, f, indent=2)
print('Baseline complete.')
"

echo "=== Baseline complete ==="
