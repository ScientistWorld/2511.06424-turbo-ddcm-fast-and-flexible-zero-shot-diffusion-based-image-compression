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

mkdir -p /home/user/pkgs/lib/python3.12/site-packages

# Fix: /etc/debian_version may be a directory in the overlay (FUSE confusion);
# pip's distro module expects it as a file. Remove it first to expose base file.
rm -rf /etc/debian_version
echo "debian" > /etc/debian_version

# Disable pip version check to avoid distro module issues
export PIP_DISABLE_PIP_VERSION_CHECK=1

# Ensure pip is available for Python 3.12
/usr/local/bin/python3.12 -m ensurepip 2>/dev/null || true

# Skip reinstallation if packages already exist (common case on retry)
if [ -d /home/user/pkgs/lib/python3.12/site-packages/torch ] && \
   [ -d /home/user/pkgs/lib/python3.12/site-packages/diffusers ]; then
    echo "Packages already installed, skipping reinstallation."
    du -sh /home/user/pkgs/lib/python3.12/site-packages/ 2>/dev/null
    exit 0
fi

echo "Installing PyTorch with CUDA 12.1..."
/usr/local/bin/python3.12 -m pip install --prefix /home/user/pkgs \
    --index-url https://download.pytorch.org/whl/cu121 \
    torch==2.5.1+cu121 \
    torchvision==0.20.1+cu121

echo "Installing other dependencies..."
/usr/local/bin/python3.12 -m pip install --prefix /home/user/pkgs \
    diffusers transformers accelerate scipy pillow

echo "Setup complete."
echo "Packages installed to: /home/user/pkgs"
du -sh /home/user/pkgs/lib/python3.12/site-packages/ 2>/dev/null
