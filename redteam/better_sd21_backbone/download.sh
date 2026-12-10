#!/bin/bash
# Fetch Stable Diffusion 2.1 Base (the paper's backbone) on an internet node.
# stabilityai/stable-diffusion-2-1-base is gated/removed; this uses the
# sd2-community mirror. ~5 GB into redteam/_downloads (gitignored).
set -euo pipefail
D=/home/user/redteam/_downloads/sd-2-1-base
base=https://huggingface.co/sd2-community/stable-diffusion-2-1-base/resolve/main
for f in model_index.json scheduler/scheduler_config.json text_encoder/config.json \
         text_encoder/model.safetensors tokenizer/merges.txt tokenizer/special_tokens_map.json \
         tokenizer/tokenizer_config.json tokenizer/vocab.json unet/config.json \
         unet/diffusion_pytorch_model.safetensors vae/config.json \
         vae/diffusion_pytorch_model.safetensors feature_extractor/preprocessor_config.json; do
    mkdir -p "$D/$(dirname "$f")"
    [ -s "$D/$f" ] || curl -sfL --retry 3 -o "$D/$f" "$base/$f"
done
