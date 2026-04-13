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

# Ensure /tmp is used for all caches — overrides any UV_CACHE_DIR from the environment.
# This is critical when running inside the container with a read-only scratch fs.
unset UV_CACHE_DIR UV_TOOL_DIR
export TMPDIR=/tmp
export PIP_DISABLE_PIP_VERSION_CHECK=1

# Check if already installed — verify both file exists AND torch is importable.
# This is the primary mechanism to avoid re-downloading (20-min timeout).
if [ -f "$PKG_DIR/torch/__init__.py" ] && \
   python3 -c "import sys; sys.path.insert(0, '$PKG_DIR'); import torch" 2>/dev/null; then
    echo "Packages already installed at $PKG_DIR (skipping)"
    du -sh "$PKG_DIR" 2>/dev/null
    exit 0
fi

echo "Pre-installing PyTorch CUDA 12.1 to /home/user/pkgs..."
python3 -m pip install --target "$PKG_DIR" \
    --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cu121 \
    torch==2.5.1+cu121 torchvision==0.20.1+cu121 2>&1 | tail -5

echo "Pre-installing other dependencies..."
python3 -m pip install --target "$PKG_DIR" \
    --no-cache-dir \
    diffusers transformers accelerate scipy pillow 2>&1 | tail -5

echo "Pre-installation complete."
du -sh "$PKG_DIR" 2>/dev/null