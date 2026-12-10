#!/bin/bash
# Install Python dependencies for the Turbo-DDCM reproduction.
#
# The scheduler runs this inside the Apptainer container. Keep this file to
# Python package installation only; datasets and model weights are handled by
# scripts/download.sh on an internet-enabled node.

set -euo pipefail

unset UV_CACHE_DIR UV_TOOL_DIR UV_NO_CACHE PIP_CACHE_DIR
export TMPDIR=/tmp
export UV_CACHE_DIR=/tmp/uv_cache
export UV_TOOL_DIR=/tmp/uv_tools
export UV_LINK_MODE=copy
export UV_SYSTEM_PYTHON=1
export UV_BREAK_SYSTEM_PACKAGES=1
export PIP_DISABLE_PIP_VERSION_CHECK=1

if command -v uv >/dev/null 2>&1; then
    UVCMD="$(command -v uv)"
elif [ -x /opt/uv/bin/uv ]; then
    UVCMD=/opt/uv/bin/uv
else
    echo "ERROR: uv is required by the reproduction protocol but was not found." >&2
    exit 1
fi

python3 --version
"$UVCMD" --version

"$UVCMD" pip install --system \
    --index-url https://download.pytorch.org/whl/cu121 \
    torch==2.5.1+cu121 torchvision==0.20.1+cu121

"$UVCMD" pip install --system \
    "transformers>=4.46,<4.47" \
    "diffusers>=0.30.0,<0.31.0" \
    accelerate \
    scipy \
    pillow \
    safetensors \
    requests \
    tqdm \
    pyyaml \
    huggingface-hub \
    tokenizers \
    regex \
    filelock \
    numpy \
    packaging \
    psutil

# Evaluation metrics (LPIPS / FID as in the paper). Installed without
# touching the pinned torch build.
"$UVCMD" pip install --system \
    "torchmetrics==1.6.1" \
    "torch-fidelity==0.3.0" \
    "lightning-utilities>=0.11"

python3 - <<'PY'
import diffusers
import torch
import torch_fidelity
import torchmetrics
import transformers
print("torchmetrics", torchmetrics.__version__, "torch_fidelity", torch_fidelity.__version__)

print("torch", torch.__version__, "cuda_available", torch.cuda.is_available())
print("diffusers", diffusers.__version__)
print("transformers", transformers.__version__)
PY
