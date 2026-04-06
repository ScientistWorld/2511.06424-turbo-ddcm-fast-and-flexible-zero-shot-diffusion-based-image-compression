#!/bin/bash
# Job script for Turbo-DDCM reproduction.
#
# Runs inside the compute container with GPU(s) available.
set -e

cd /home/user

echo "=== Turbo-DDCM GPU Job ==="
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"

# Verify data
echo "Kodak24 images: $(ls /home/user/data/kodak24/*.png 2>/dev/null | wc -l)"
echo "SDXL model: $(ls /home/user/shared/models/SDXL-base-1.0/*.safetensors 2>/dev/null | wc -l)"

# Set Python path
export PYTHONPATH=/home/user/pkgs/lib/python3.12/site-packages

# Test torch
python3 -c "import sys; sys.path.insert(0, '/home/user/pkgs/lib/python3.12/site-packages'); import torch; print(f'torch {torch.__version__}, cuda {torch.cuda.is_available()}')"

# Run evaluation
bash scripts/evaluate.sh

echo "=== Job complete ==="
