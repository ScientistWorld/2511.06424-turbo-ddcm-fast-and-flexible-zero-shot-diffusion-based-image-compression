#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.
#
set -e

# IMPORTANT: The root filesystem is small. All package downloads
# and installations MUST go to /home/user/pkgs to avoid disk space issues.

# Use uv for fast installation
export UV_CACHE_DIR=/home/user/.uv/cache
export UV_TOOL_DIR=/home/user/.uv/tools
mkdir -p "$UV_CACHE_DIR" "$UV_TOOL_DIR"
mkdir -p /home/user/pkgs/lib/python3.10/site-packages

# Disable pip version check to avoid distro module issues
export PIP_DISABLE_PIP_VERSION_CHECK=1

# Skip reinstallation if packages already exist (common case on retry)
if [ -d /home/user/pkgs/lib/python3.10/site-packages/torch ] && \
   [ -d /home/user/pkgs/lib/python3.10/site-packages/diffusers ]; then
    echo "Packages already installed, skipping reinstallation."
    du -sh /home/user/pkgs/lib/python3.10/site-packages/ 2>/dev/null
    exit 0
fi

echo "Installing PyTorch with CUDA 12.1..."
uv pip install --system --prefix /home/user/pkgs \
    --index-url https://download.pytorch.org/whl/cu121 \
    torch==2.5.1+cu121 \
    torchvision==0.20.1+cu121 2>&1 | tail -5

echo "Installing other dependencies..."
uv pip install --system --prefix /home/user/pkgs \
    diffusers transformers accelerate scipy pillow 2>&1 | tail -5

echo "Setup complete."
echo "Packages installed to: /home/user/pkgs"
du -sh /home/user/pkgs/lib/python3.10/site-packages/ 2>/dev/null