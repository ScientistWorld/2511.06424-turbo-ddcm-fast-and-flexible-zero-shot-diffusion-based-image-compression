# Research Direction

## Research Problem
How can we efficiently compress images using a pretrained diffusion model as a zero-shot codec? The core challenge is that diffusion models require hundreds of denoising steps (each requiring an expensive neural network evaluation) to reconstruct images with good quality. Turbo-DDCM addresses this by combining multiple noise vectors at each step, dramatically reducing the number of required denoising steps while maintaining competitive compression quality.

## Core Contribution
Turbo-DDCM's key innovation is a **closed-form thresholding algorithm** for combining multiple codebook noise vectors at each diffusion step. Unlike DDCM's greedy matching pursuit (which is O(M·2^C·K·d)), the thresholding approach is O(K) — selecting the top-M atoms by correlation with the residual. This enables:
1. Using many atoms per step (M up to hundreds vs DDCM's practical limit of ~6)
2. Nearly constant runtime as M increases
3. 95% reduction in diffusion steps (20 vs 500-1000)

The scientist should work on improving this core contribution: **efficient multi-atom noise combination for faster zero-shot diffusion compression**.

## Approach Scope
The scientist may focus on:
- **Efficiency improvements**: Making the thresholding or atom selection faster
- **Quality improvements**: Better quantization of coefficients, better atom selection criteria
- **Better bit protocols**: More efficient encoding of selected atoms
- **Improved diffusion scheduling**: Better DDIM or DDPM step strategies
- **Different backbones**: Applying the method to different latent diffusion models
- **Variants**: Priority-aware compression, distortion-controlled compression

## Out of Bounds
- **Replacing the thresholding approach** with a fundamentally different compression method (e.g., directly training a compression model, using MSE-based optimization for noise selection). The core innovation is the efficient atom combination strategy.
- **Fine-tuning the diffusion model** for compression. This defeats the zero-shot nature of the method.
- **Using a non-diffusion backbone** (e.g., autoregressive models, VQ-VAE only). The paper's contribution is specifically about using diffusion models zero-shot.
- **Bypassing the codebook mechanism** entirely. The method's reproducibility depends on the shared codebooks.
