#!/bin/bash
# Install Python packages into /home/user/pkgs (pre-install for container overlay).
#
# This script pre-installs packages on the login node BEFORE submitting jobs.
# When the container runs setup.sh, the packages are already in /home/user/pkgs
# and can be detected and skipped (avoiding the 20-min download timeout).
#
set -e

PKG_DIR=/home/user/pkgs/lib/python3.12/site-packages
mkdir -p "$PKG_DIR"

# Check if already installed — verify both file exists AND torch is importable
if [ -f "$PKG_DIR/torch/__init__.py" ] && python3 -c "import sys; sys.path.insert(0, '$PKG_DIR'); import torch" 2>/dev/null; then
    echo "Packages already installed at $PKG_DIR"
    du -sh "$PKG_DIR" 2>/dev/null
    exit 0
fi

export PIP_DISABLE_PIP_VERSION_CHECK=1
# Use /tmp for uv cache to avoid read-only filesystem issues in container
export UV_CACHE_DIR=/tmp/uv_cache
export UV_TOOL_DIR=/tmp/uv_tools
export UV_LINK_MODE=copy
export UV_HTTP_TIMEOUT=300

echo "Pre-installing PyTorch CUDA 12.1 to /home/user/pkgs..."
python3 -m pip install --target "$PKG_DIR" \
    --index-url https://download.pytorch.org/whl/cu121 \
    torch==2.5.1+cu121 torchvision==0.20.1+cu121 2>&1 | tail -5

echo "Pre-installing other dependencies..."
python3 -m pip install --target "$PKG_DIR" \
    diffusers transformers accelerate scipy pillow 2>&1 | tail -5

echo "Pre-installation complete."
du -sh "$PKG_DIR" 2>/dev/null