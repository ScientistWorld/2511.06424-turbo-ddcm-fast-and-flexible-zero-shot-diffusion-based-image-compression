#!/bin/bash
# Download all data and models needed for Turbo-DDCM reproduction.
#
# Estimated total download size: ~25 GB
# - Stable Diffusion XL Base 1.0 diffusers snapshot: ~20-25 GB
# - Kodak24 dataset: ~2 MB (to workspace data/)
#
# Storage:
# - SDXL goes to data/downloads/models/SDXL-base-1.0/
# - Kodak24 goes to data/kodak24/
#
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR/.."

echo "=== Downloading Stable Diffusion XL Base 1.0 ==="
if [ -e "data/downloads/models/SDXL-base-1.0/model_index.json" ]; then
    echo "SDXL Base already exists in downloads"
else
    if command -v huggingface-cli >/dev/null 2>&1; then
        huggingface-cli download stabilityai/stable-diffusion-xl-base-1.0 \
            --local-dir data/downloads/models/SDXL-base-1.0 \
            --exclude "*.msgpack" "*.onnx" "*.bin" "vae_encoder/*" "vae_decoder/*"
    else
        python3 -c "
from huggingface_hub import snapshot_download
import os

os.makedirs('data/downloads/models', exist_ok=True)
print('Downloading SDXL Base 1.0...')
snapshot_download(
    'stabilityai/stable-diffusion-xl-base-1.0',
    local_dir='data/downloads/models/SDXL-base-1.0',
    local_dir_use_symlinks=False,
    ignore_patterns=['*.msgpack', '*.onnx', '*.bin', 'vae_encoder/*', 'vae_decoder/*'],
)
print('SDXL Base downloaded!')
"
    fi
fi

echo "=== Downloading Kodak24 dataset ==="
KODAK_DIR="data/kodak24"
mkdir -p "$KODAK_DIR"

# Kodak24: 24 PNG images. URL verified 2026-05-17.
KODAK_URL_BASE="https://www.r0k.us/graphics/kodak/kodak"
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
echo -n "SDXL Base: "
if [ -e "data/downloads/models/SDXL-base-1.0/model_index.json" ]; then
    du -sh "data/downloads/models/SDXL-base-1.0"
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
