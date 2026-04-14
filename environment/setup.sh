#!/bin/bash
# Install Python packages into /home/user/pkgs (pre-install for container overlay).
#
# This script pre-installs packages on the login node BEFORE submitting jobs.
# When the container runs setup.sh, the packages are already in /home/user/pkgs
# and can be detected and skipped (avoiding the 20-min download timeout).
#
set -e

# Diagnostics: show filesystem state
echo "=== Filesystem diagnostics ==="
echo "PATH=$PATH"
echo "/usr/bin/python3.12 exists: $(test -e /usr/bin/python3.12 && echo YES || echo NO)"
echo "/usr/bin/python3.12 executable: $(test -x /usr/bin/python3.12 && echo YES || echo NO)"
echo "/usr/local/bin/python3.12 exists: $(test -e /usr/local/bin/python3.12 && echo YES || echo NO)"
echo "/usr/local/bin/python3.12 executable: $(test -x /usr/local/bin/python3.12 && echo YES || echo NO)"
echo "/usr/local/cuda/bin/python3.12 exists: $(test -e /usr/local/cuda/bin/python3.12 && echo YES || echo NO)"
echo "/usr/bin/python3 exists: $(test -e /usr/bin/python3 && echo YES || echo NO)"
echo "/usr/bin/python3 executable: $(test -x /usr/bin/python3 && echo YES || echo NO)"
echo "=== End diagnostics ==="

PKG_DIR=/home/user/pkgs/lib/python3.12/site-packages
mkdir -p "$PKG_DIR"

# CRITICAL: Unset ALL UV/pip cache variables before any install call.
# The host injects UV_CACHE_DIR=/scratch/... which is read-only inside the container.
unset UV_CACHE_DIR UV_TOOL_DIR UV_NO_CACHE PIP_CACHE_DIR
export TMPDIR=/tmp
export PIP_DISABLE_PIP_VERSION_CHECK=1

# Find python3.12 — hardcoded paths, avoid relying on PATH or command -v
# which may return stale results from the build environment.
pycmd=
for candidate in \
    /usr/local/cuda/bin/python3.12 \
    /usr/local/cuda/bin/python3 \
    /usr/bin/python3.12 \
    /usr/local/bin/python3.12; do
    if [ -x "$candidate" ]; then
        pycmd="$candidate"
        break
    fi
done

if [ -z "$pycmd" ]; then
    echo "ERROR: No python3.12 found. PATH=$PATH" >&2
    exit 1
fi
echo "setup.sh: using $pycmd"
"$pycmd" --version

# Set LD_LIBRARY_PATH so torch can find bundled CUDA libs (cublas, cudnn, etc.)
# before we test whether torch is importable.
export LD_LIBRARY_PATH=/home/user/pkgs/lib/python3.12/site-packages/nvidia/cublas/lib:/home/user/pkgs/lib/python3.12/site-packages/nvidia/cudnn/lib:/home/user/pkgs/lib/python3.12/site-packages/nvidia/nccl/lib:/home/user/pkgs/lib/python3.12/site-packages/nvidia/cuda_runtime/lib:/home/user/pkgs/lib/python3.12/site-packages/nvidia/cuda_nvrtc/lib:/home/user/pkgs/lib/python3.12/site-packages/nvidia/cusolver/lib:/home/user/pkgs/lib/python3.12/site-packages/nvidia/cusparse/lib:/home/user/pkgs/lib/python3.12/site-packages/nvidia/cuda_cupti/lib:/home/user/pkgs/lib/python3.12/site-packages/nvidia/curand/lib:/home/user/pkgs/lib/python3.12/site-packages/nvidia/cufft/lib:/home/user/pkgs/lib/python3.12/site-packages/nvidia/nvjitlink/lib:$LD_LIBRARY_PATH

# Check if already installed — verify both file exists AND torch is importable.
# This is the primary mechanism to avoid re-downloading (20-min timeout).
if [ -f "$PKG_DIR/torch/__init__.py" ] && \
   "$pycmd" -c "import sys; sys.path.insert(0, '$PKG_DIR'); import torch" 2>/dev/null; then
    echo "Packages already installed at $PKG_DIR (skipping)"
    du -sh "$PKG_DIR" 2>/dev/null
    exit 0
fi

echo "Pre-installing PyTorch CUDA 12.1 to /home/user/pkgs..."
"$pycmd" -m pip install --target "$PKG_DIR" \
    --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cu121 \
    torch==2.5.1+cu121 torchvision==0.20.1+cu121 2>&1 | tail -5

echo "Pre-installing other dependencies..."
"$pycmd" -m pip install --target "$PKG_DIR" \
    --no-cache-dir \
    diffusers transformers accelerate scipy pillow 2>&1 | tail -5

echo "Pre-installation complete."
du -sh "$PKG_DIR" 2>/dev/null