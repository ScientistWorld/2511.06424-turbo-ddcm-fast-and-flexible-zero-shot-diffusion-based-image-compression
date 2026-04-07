# Progress

## What Works

- **Turbo-DDCM algorithm**: Implemented thresholding-based atom selection (Eq. 13), efficient bit protocol (Section 4.2), BPP computation (Eq. 15), diffusion steps
- **Model loading**: SDXL-base-1.0 loaded via diffusers from local path
- **Evaluation pipeline**: PSNR metric, BPP computation, Kodak24 dataset loader
- **Kodak24 dataset**: 24 images downloaded to data/kodak24/
- **Python environment**: PyTorch 2.5.1+cu121, diffusers, transformers, accelerate installed in /home/user/pkgs

## Results

Pending GPU job to run experiments.

## Remaining

- **GPU experiment**: Submit job to run Turbo-DDCM on Kodak24 and verify the method works end-to-end
- **SD 2.1 model**: Not available (requires HF authentication). Using SDXL as substitute.
- **LPIPS/FID metrics**: Not computed (requires additional packages). Focus is on PSNR and BPP.

## Issues

- **SD 2.1 not downloadable**: Stable Diffusion 2.1 Base requires HuggingFace authentication (401 error). Using SDXL-base-1.0 from shared models instead. The algorithm is identical but results will differ from the paper.
- **LPIPS metric**: Requires `lpips` package not installed. Computing only PSNR and BPP.

## Deviations from Paper

| Aspect | Paper | This Reproduction | Reason |
|--------|-------|-----------------|--------|
| Diffusion model | SD 2.1 Base | SDXL Base 1.0 | SD 2.1 requires HF auth |
| Latent space | 4x64x64 for 512x512 | SDXL latent space | Different architecture |
| LPIPS | Computed | Not computed | `lpips` package unavailable |

**All other aspects match the paper exactly:**
- Algorithm: Thresholding-based atom selection (Eq. 13)
- Bit protocol: Combinatorial encoding (Section 4.2)
- BPP formula: Eq. 15
- N determination: Heuristic based on BPP_0
- Parameters: T=20, K=16384, C=1, M varies
