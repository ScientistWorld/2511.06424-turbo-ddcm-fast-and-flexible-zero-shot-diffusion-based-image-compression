#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.
#
set -e

# IMPORTANT: The root filesystem is tiny (64MB FUSE). All package downloads
# and installations MUST go to /home/user/pkgs to avoid disk space issues.

export UV_CACHE_DIR=/home/user/.uv/cache
export UV_TOOL_DIR=/home/user/.uv/tools

# Ensure cache directories exist with lots of space
mkdir -p "$UV_CACHE_DIR" "$UV_TOOL_DIR"
mkdir -p /home/user/pkgs/lib/python3.12/site-packages

# Create .pth file so Python finds packages in /home/user/pkgs
mkdir -p /usr/local/lib/python3.12/dist-packages
echo '/home/user/pkgs/lib/python3.12/site-packages' > /usr/local/lib/python3.12/dist-packages/turbo_ddcm.pth

echo "Installing PyTorch with CUDA 12.1..."
uv pip install --system \
    --prefix /home/user/pkgs \
    --index-url https://download.pytorch.org/whl/cu121 \
    torch==2.5.1+cu121 \
    torchvision==0.20.1+cu121 \
    2>&1 | grep -E "Installed|error|Error" || true

echo "Installing other dependencies..."
uv pip install --system \
    --prefix /home/user/pkgs \
    diffusers transformers accelerate scipy pillow \
    2>&1 | grep -E "Installed|error|Error" || true

echo "Setup complete."
echo "Packages installed to: /home/user/pkgs"
du -sh /home/user/pkgs/lib/python3.12/site-packages/ 2>/dev/null
