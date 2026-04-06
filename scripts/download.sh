#!/bin/bash
# Download all data and models needed for Turbo-DDCM reproduction.
#
# Estimated total download size: ~5-6 GB
# - Stable Diffusion 2.1 Base: ~5 GB (to shared models)
# - Kodak24 dataset: ~2 MB (to workspace data/)
#
# Storage:
# - SD 2.1 goes to shared/models/hf/ (reusable across papers)
# - Kodak24 goes to data/kodak24/
#
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR/.."

echo "=== Downloading Stable Diffusion 2.1 Base ==="
# Check if already downloaded
if [ -d "/home/user/shared/models/hf/stabilityai--stable-diffusion-2-1-base" ]; then
    echo "SD 2.1 Base already exists in shared models"
elif [ -d "/home/user/shared/models/hf/stabilityai/stable-diffusion-2-1-base" ]; then
    echo "SD 2.1 Base already exists in shared models (alternative path)"
else
    export PYTHONPATH=/home/user/pkgs/lib/python3.12/site-packages
    python3 -c "
import sys
sys.path.insert(0, '/home/user/pkgs/lib/python3.12/site-packages')
from huggingface_hub import snapshot_download
import os

os.makedirs('/home/user/shared/models/hf', exist_ok=True)
print('Downloading SD 2.1 Base...')
snapshot_download(
    'stabilityai/stable-diffusion-2-1-base',
    cache_dir='/home/user/shared/models/hf',
    local_dir='/home/user/shared/models/hf/stabilityai--stable-diffusion-2-1-base',
    local_dir_use_symlinks=False,
    ignore_patterns=['*.msgpack', '*.h5', '*.ot'],
)
print('SD 2.1 Base downloaded!')
"
fi

echo "=== Downloading Kodak24 dataset ==="
KODAK_DIR="data/kodak24"
mkdir -p "$KODAK_DIR"

# Kodak24: 24 PNG images
# Available from multiple mirrors
KODAK_URL_BASE="http://r0k.us/graphics/kodak/images"
DEST_BASE="$KODAK_DIR"

if [ ! -f "${DEST_BASE}/kodim01.png" ]; then
    echo "Downloading Kodak24 images..."
    for i in $(seq -w 1 24); do
        if [ ! -f "${DEST_BASE}/kodim${i}.png" ]; then
            wget -q --timeout=30 -nc "${KODAK_URL_BASE}/kodim${i}.png" \
                -O "${DEST_BASE}/kodim${i}.png" || \
            echo "Warning: Could not download kodim${i}.png"
            echo -n "."
        fi
    done
    echo ""
    echo "Kodak24 download complete."
else
    echo "Kodak24 already exists"
fi

echo "=== Verifying downloads ==="
echo -n "SD 2.1 Base: "
if [ -d "/home/user/shared/models/hf/stabilityai--stable-diffusion-2-1-base" ]; then
    du -sh "/home/user/shared/models/hf/stabilityai--stable-diffusion-2-1-base"
else
    echo "NOT FOUND"
fi

echo -n "Kodak24: "
if [ -d "$KODAK_DIR" ]; then
    echo "$(ls "$KODAK_DIR"/*.png 2>/dev/null | wc -l) images"
else
    echo "NOT FOUND"
fi

echo "=== Download complete ==="
