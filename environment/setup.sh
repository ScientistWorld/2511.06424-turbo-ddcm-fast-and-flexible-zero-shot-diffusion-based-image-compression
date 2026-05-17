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

TORCH_OK=0
if [ -f "$PKG_DIR/torch/version.py" ] && grep -q "2.5.1+cu121" "$PKG_DIR/torch/version.py"; then
    TORCH_OK=1
fi

if [ "$TORCH_OK" -ne 1 ]; then
    echo "Removing stale/incompatible Torch and CUDA wheel packages from $PKG_DIR"
    rm -rf "$PKG_DIR"/torch "$PKG_DIR"/torch-* "$PKG_DIR"/torchvision "$PKG_DIR"/torchvision-* \
           "$PKG_DIR"/triton "$PKG_DIR"/triton-* "$PKG_DIR"/nvidia "$PKG_DIR"/nvidia_*
fi

echo "Pre-installing PyTorch CUDA 12.1 to /home/user/pkgs..."
"$pycmd" -m pip install --target "$PKG_DIR" --upgrade \
    --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cu121 \
    torch==2.5.1+cu121 torchvision==0.20.1+cu121 2>&1 | tail -5

echo "Pre-installing other dependencies..."
"$pycmd" -m pip install --target "$PKG_DIR" --no-cache-dir --upgrade --no-deps \
    "transformers>=4.46,<4.47" \
    "diffusers>=0.30.0,<0.31.0" \
    accelerate scipy pillow safetensors requests tqdm pyyaml huggingface-hub tokenizers regex filelock numpy packaging psutil 2>&1 | tail -5

echo "Pre-installation complete."
du -sh "$PKG_DIR" 2>/dev/null
