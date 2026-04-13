#!/bin/bash
# Install Python packages into /home/user/pkgs (pre-install for container overlay).
#
# This script pre-installs packages on the login node BEFORE submitting jobs.
# When the container runs setup.sh, the packages are already in /home/user/pkgs
# and can be detected and skipped (avoiding the 20-min download timeout).
#
set -e

mkdir -p /home/user/pkgs/lib/python3.12/site-packages

# Check if already installed
if [ -f /home/user/pkgs/lib/python3.12/site-packages/torch/__init__.py ]; then
    echo "Packages already installed at /home/user/pkgs/lib/python3.12/site-packages"
    du -sh /home/user/pkgs/lib/python3.12/site-packages/ 2>/dev/null
    exit 0
fi

export PIP_DISABLE_PIP_VERSION_CHECK=1
export UV_CACHE_DIR=/home/user/.uv/cache
export UV_TOOL_DIR=/home/user/.uv/tools

echo "Pre-installing PyTorch CUDA 12.1 to /home/user/pkgs..."
python3 -m pip install --target /home/user/pkgs/lib/python3.12/site-packages \
    --index-url https://download.pytorch.org/whl/cu121 \
    torch==2.5.1+cu121 torchvision==0.20.1+cu121 2>&1 | tail -5

echo "Pre-installing other dependencies..."
python3 -m pip install --target /home/user/pkgs/lib/python3.12/site-packages \
    diffusers transformers accelerate scipy pillow 2>&1 | tail -5

echo "Pre-installation complete."
du -sh /home/user/pkgs/lib/python3.12/site-packages/ 2>/dev/null