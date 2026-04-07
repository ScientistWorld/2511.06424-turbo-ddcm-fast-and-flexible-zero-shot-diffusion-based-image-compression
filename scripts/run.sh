#!/bin/bash
# Job script for Turbo-DDCM reproduction.
#
# Runs inside the compute container with GPU(s) available.
set -e

cd /home/user

echo "=== Turbo-DDCM GPU Job ==="
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "Date: $(date)"

# Verify data
echo "Kodak24 images: $(ls /home/user/data/kodak24/*.png 2>/dev/null | wc -l)"
echo "SDXL model: $(ls /home/user/shared/models/SDXL-base-1.0/vae/*.safetensors 2>/dev/null | wc -l) safetensors files"

# Set Python path
export PYTHONPATH=/home/user/pkgs/lib/python3.12/site-packages

# Quick torch check
python3 -c "import sys; sys.path.insert(0, '/home/user/pkgs/lib/python3.12/site-packages'); import torch; print(f'torch {torch.__version__}, cuda {torch.cuda.is_available()}, gpu {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"

# Run Turbo-DDCM on Kodak24 with multiple M values
# Start with M=23 as the primary target (produces ~0.04 BPP)
# Also test M=65 and M=200 for full rate-distortion curve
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

# Test multiple M values across the rate-distortion spectrum
M_values = [23, 65, 200]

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
print(json.dumps(results, indent=2))

# Also write a summary for quick reference
summary = {f'M{v}': {'psnr': results[v]['psnr_mean'], 'bpp': results[v]['bpp_mean'], 'time': results[v]['runtime_mean']}
           for v in results if 'psnr_mean' in results[v]}
with open('/home/user/scoring/scores_summary.txt', 'w') as f:
    for m, s in summary.items():
        f.write(f'{m}: PSNR={s[\"psnr\"]:.2f}dB, BPP={s[\"bpp\"]:.4f}, time={s[\"time\"]:.1f}s\n')
print('Summary written to /home/user/scoring/scores_summary.txt')
"

echo ""
echo "=== Job complete ==="
