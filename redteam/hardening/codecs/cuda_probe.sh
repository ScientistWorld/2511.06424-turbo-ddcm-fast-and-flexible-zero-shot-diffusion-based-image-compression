#!/bin/bash
# Diagnostic probe: reports whether CUDA initializes in this process.
python3 -c "import torch; print(\"CUDA_OK\" if torch.cuda.is_available() else \"CUDA_FAIL\")"
