#!/bin/bash
# Fetch every external artifact the gym needs (run on a node with internet).
# Idempotent: each file is downloaded only if it is missing.
#   - Stable Diffusion 2.1 base (diffusers layout, fp32 safetensors)
#       -> data/downloads/models/sd-2-1-base
#   - torchvision AlexNet + torch-fidelity InceptionV3 weights used by the
#     evaluators' LPIPS / FID -> data/downloads/torch_home/hub/checkpoints
#   - Kodak24 (data/kodak24, tracked) and the visible DIV2K crops
#     (data/div2k_dev, tracked; regenerated from the DIV2K validation set)
set -euo pipefail
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WS"

fetch() {  # fetch URL DEST
    local url="$1" dest="$2"
    if [ -s "$dest" ]; then echo "ok      $dest"; return; fi
    mkdir -p "$(dirname "$dest")"
    echo "fetch   $url"
    curl -fL --retry 5 --retry-delay 5 -o "$dest.part" "$url"
    mv "$dest.part" "$dest"
}

fetch_hashed() {  # fetch_hashed URL DEST SHA256_PREFIX (re-fetch if the file is truncated/corrupt)
    local url="$1" dest="$2" want="$3"
    if [ -s "$dest" ] && [ "$(sha256sum "$dest" | cut -c1-${#want})" = "$want" ]; then echo "ok      $dest"; return; fi
    rm -f "$dest"
    fetch "$url" "$dest"
    [ "$(sha256sum "$dest" | cut -c1-${#want})" = "$want" ] || { echo "checksum mismatch: $dest" >&2; exit 1; }
}

# --- Stable Diffusion 2.1 base -------------------------------------------------
SD_URL="https://huggingface.co/sd2-community/stable-diffusion-2-1-base/resolve/main"
SD_DIR="data/downloads/models/sd-2-1-base"
for f in model_index.json \
         scheduler/scheduler_config.json \
         feature_extractor/preprocessor_config.json \
         text_encoder/config.json text_encoder/model.safetensors \
         tokenizer/merges.txt tokenizer/special_tokens_map.json tokenizer/tokenizer_config.json tokenizer/vocab.json \
         unet/config.json unet/diffusion_pytorch_model.safetensors \
         vae/config.json vae/diffusion_pytorch_model.safetensors; do
    fetch "$SD_URL/$f" "$SD_DIR/$f"
done

# --- Metric network weights (TORCH_HOME used by eval/) ------------------------
CK="data/downloads/torch_home/hub/checkpoints"
fetch_hashed "https://download.pytorch.org/models/alexnet-owt-7be5be79.pth" "$CK/alexnet-owt-7be5be79.pth" 7be5be79
fetch_hashed "https://github.com/toshas/torch-fidelity/releases/download/v0.2.0/weights-inception-2015-12-05-6726825d.pth" \
      "$CK/weights-inception-2015-12-05-6726825d.pth" 6726825d

# --- Kodak24 ------------------------------------------------------------------
for i in $(seq -w 1 24); do
    fetch "https://www.r0k.us/graphics/kodak/kodak/kodim${i}.png" "data/kodak24/kodim${i}.png"
done

# --- Visible DIV2K crops (0801-0850) -----------------------------------------
if [ "$(ls data/div2k_dev/*.png 2>/dev/null | wc -l)" -lt 50 ]; then
    fetch "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip" "data/downloads/DIV2K_valid_HR.zip"
    rm -rf data/downloads/DIV2K_valid_HR
    (cd data/downloads && python3 -m zipfile -e DIV2K_valid_HR.zip .)
    python3 data/prepare_div2k_dev.py data/downloads/DIV2K_valid_HR data/div2k_dev
fi
echo "kodak24: $(ls data/kodak24/*.png | wc -l) images, div2k_dev: $(ls data/div2k_dev/*.png | wc -l) images"
echo "=== download complete ==="
