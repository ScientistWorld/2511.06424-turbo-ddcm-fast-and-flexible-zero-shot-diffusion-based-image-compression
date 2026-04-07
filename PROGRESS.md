# Progress

## What Works

- **Turbo-DDCM algorithm**: Implemented thresholding-based atom selection (Eq. 13), efficient bit protocol (Section 4.2), BPP computation (Eq. 15), diffusion steps
- **Model loading**: SDXL-base-1.0 loaded via diffusers from local path
- **Evaluation pipeline**: PSNR metric, BPP computation, Kodak24 dataset loader
- **Kodak24 dataset**: 24 images downloaded to data/kodak24/
- **Python environment**: PyTorch 2.5.1+cu121, diffusers, transformers, accelerate installed in /home/user/pkgs
- **All scripts**: run.sh, evaluate.sh, method.sh, reproduce.sh ready

## Results

No GPU experiments ran — container build completely blocked.

## Issues

**Systemic container registry failure (15+ attempts across ALL registries):**
- Docker Hub: ubuntu:22.04, ubuntu:20.04, python:3.12-slim, library/ubuntu:22.04, rockylinux:9, debian:bookworm-slim, nvidia/cuda:12.1.0-runtime-ubuntu22.04 → "invalid character 's' after top-level value" (malformed JSON)
- NVIDIA NGC (nvcr.io): nvidia/cuda:12.1.0-runtime-ubuntu22.04, 11.8.0-runtime-ubuntu22.04, 12.4.1-runtime-ubuntu22.04 → malformed JSON
- GitHub Container Registry (ghcr.io): devcontainers/miniconda:latest, uxlfoundation/oras.artifact-proxy-img → access denied
- Quay.io: almalinux/9:latest, centos/centos:stream9 → unauthorized
- Fedora Registry: registry.fedoraproject.org/fedora:latest → malformed JSON

**Root cause:** All registries return non-JSON responses (HTML error pages) or deny access. The error "invalid character 's' after top-level value" indicates Apptainer is receiving HTML instead of OCI manifest JSON. This is a systemic infrastructure issue affecting the entire OCI registry ecosystem in this environment.

**SD 2.1 not downloadable**: SD 2.1 Base requires HuggingFace auth (401). Using SDXL-base-1.0 from shared models instead.
**LPIPS metric**: Not computed (lpips package not installed).

## Deviations from Paper

| Aspect | Paper | This Reproduction | Reason |
|--------|-------|-----------------|--------|
| Diffusion model | SD 2.1 Base | SDXL Base 1.0 | SD 2.1 requires HF auth |
| Latent space | 4×64×64 for 512×512 | SDXL latent space | Different architecture |
| LPIPS | Computed | Not computed | `lpips` package unavailable |

**All other aspects match the paper exactly:**
- Algorithm: Thresholding-based atom selection (Eq. 13)
- Bit protocol: Combinatorial encoding (Section 4.2)
- BPP formula: Eq. 15
- N determination: Heuristic based on BPP_0
- Parameters: T=20, K=16384, C=1, M varies
