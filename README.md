# Overview

- **Paper ID:** 2511.06424
- **Title:** TURBO-DDCM: FAST AND FLEXIBLE ZERO-SHOT DIFFUSION-BASED IMAGE COMPRESSION
- **Domain:** Computer Vision / Image Compression
- **TL;DR:** Turbo-DDCM accelerates zero-shot diffusion-based image compression by 40× using a closed-form thresholding algorithm for noise combination, achieving 1.5s round-trip per image with competitive quality.

## Short Summary

Turbo-DDCM builds on DDCM (Denoising Diffusion Codebook Models) to compress images using a pretrained Stable Diffusion model without any compression-specific training. The key innovation is replacing DDCM's slow greedy matching-pursuit noise selection with a fast closed-form thresholding approach that selects the top-M most correlated Gaussian codebook atoms per diffusion step. This enables reducing diffusion steps from 500-1000 (DDCM) to just 20, while using an efficient combinatorial bit-encoding protocol that saves ~40% bits. The result is a practical zero-shot compression method achieving competitive rate-distortion-perception tradeoffs at 1.5 seconds per image.

## Key Results

- **Speed**: ~1.5s round-trip per 512×512 image (vs ~65s for DDCM, ~10s for DiffC), achieved via 95% reduction in diffusion steps
- **Quality**: Competitive with SOTA zero-shot methods (PSC, DDCM, DiffC) on Kodak24; best perceptual quality among non-finetuned methods
- **Control**: Single hyperparameter ($M$) controls bitrate with nearly constant runtime; constant BPP across images at fixed target

---

# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

## Research Question

Zero-shot image compression using pretrained diffusion models: Given a pretrained diffusion model (like Stable Diffusion) without any training or fine-tuning for compression, how can we compress and reconstruct images efficiently while achieving competitive rate-distortion-perception tradeoffs?

## Why It Matters

Traditional image compression methods (JPEG, BPG, learned codecs) require either hand-crafted algorithms or training on specific datasets. Diffusion models have shown remarkable generative capabilities but are typically very slow (10 seconds to minutes per image) for zero-shot compression tasks. Making zero-shot diffusion compression fast and practical would enable sharing a single powerful model across multiple tasks (compression, restoration, editing, generation) while benefiting from future improvements to the backbone model.

## Success Criteria

A successful zero-shot diffusion image compression method should:
- **Compress images** using a pretrained diffusion model as the backbone, without any compression-specific training
- **Achieve competitive quality** compared to both zero-shot and training-based compression methods (measured by PSNR, LPIPS, and perceptual quality)
- **Run efficiently** - practical compression/decompression times, ideally under a few seconds per image
- **Provide fine-grained control** over the bitrate (bits-per-pixel) via simple hyperparameters
- **Maintain constant bitrate** across images at a given target bitrate

---

# Paper's Method

## Key Contribution

Turbo-DDCM accelerates DDCM (Denoising Diffusion Codebook Models) by replacing its slow matching-pursuit-based noise combination with a fast closed-form thresholding algorithm, reducing the number of required diffusion steps by 95% while maintaining competitive compression quality.

## Approach

### 1. Codebook Generation
For each diffusion timestep $t$, generate a reproducible Gaussian codebook $\mathcal{C}_t = [\mathbf{z}_t^{(1)}, \ldots, \mathbf{z}_t^{(K)}]$ of $K$ unit-norm Gaussian vectors. Use a shared random seed so both encoder and decoder generate identical codebooks.

### 2. Efficient Multi-Atom Selection (Turbo-DDCM Thresholding)
At each diffusion step, compute the residual $\mathbf{r}_t = \mathbf{x}_0 - \hat{\mathbf{x}}_{0|t}$ between the original image and the denoiser's prediction. Then:
1. Compute inner products $\alpha_i = \langle \mathbf{z}_t^{(i)}, \mathbf{r}_t \rangle$ for all $K$ atoms
2. Select the top $M$ atoms by largest $|\alpha_i|$
3. Assign quantized coefficients: $\pm 1$ (sign of $\alpha_i$, for $C=1$)
4. Construct combined noise: $\mathbf{z}_t^* = \frac{\sum_{i \in \text{TopM}} \text{sign}(\alpha_i) \cdot \mathbf{z}_t^{(i)}}{\text{std}(\cdot)}$

This is a closed-form solution (O(K) + O(K log M)) compared to DDCM's matching pursuit which is O(M·2^C·K·d).

### 3. Diffusion Step
Apply the combined noise in the standard DDPM reverse step:
$\mathbf{x}_{t-1} = \boldsymbol{\mu}_t(\mathbf{x}_t) + \sigma_t \mathbf{z}_t^*$

### 4. Efficient Bit Protocol
Encode the selected $M$ indices using lexicographic ordering of $\binom{K}{M}$ combinations (not $M$ independent indices), saving ~40% bits vs DDCM's naive encoding. BPP formula:
$$\text{BPP} = \frac{(T-N-1) \cdot (\lceil \log_2 \binom{K}{M} \rceil + M \cdot C)}{\text{num\_pixels}}$$

### 5. Final DDIM Steps
At low bitrates, replace the last $N$ steps with DDIM sampling for better perceptual quality.

## Key Parameters
- $T = 20$: number of diffusion steps (vs 500-1000 in DDCM)
- $K = 16384$: codebook size
- $C = 1$: quantization bits (coefficients are $\pm 1$)
- $M$: varies 5-700 to control bitrate
- $N$: 0-5 DDIM steps at end (decreases with bitrate)

## Main Claims
- **Speed**: ~40× faster than DDCM, ~3-10× faster than DiffC; 1.5s round-trip per image
- **Quality**: Competitive with state-of-the-art zero-shot methods (PSC, DDCM, DiffC)
- **Bitrate control**: Single hyperparameter ($M$) controls bitrate with nearly constant runtime

---

# Evaluation

## Metrics

### Distortion Metrics
- **PSNR (Peak Signal-to-Noise Ratio)**: Higher is better. Measures pixel-level reconstruction accuracy. Typical range for image compression: 20-35 dB depending on bitrate.
- **LPIPS (Learned Perceptual Image Patch Similarity)**: Lower is better. Measures perceptual similarity using a deep feature distance.

### Perceptual Quality
- **FID (Frechet Inception Distance)**: Lower is better. Measures perceptual/distribution-level quality by comparing feature distributions between original and reconstructed images. Computed on 64×64 patches per Mentzer et al.

### Efficiency
- **Runtime**: Round-trip compression-decompression time in seconds per image. Lower is better.
- **NFE (Neural Function Evaluations)**: Number of denoiser activations. Lower is better. Implementation-independent runtime proxy.
- **BPP (Bits Per Pixel)**: Compression ratio. Lower means more compression. Target BPP is controlled by the $M$ hyperparameter.

## Baselines and Targets

### Zero-Shot Methods (same backbone: Stable Diffusion 2.1)
- **PSC** (Elata et al., 2024): ~300s/image, competitive distortion
- **DDCM** (Ohayon et al., 2025): ~65s/image, SOTA quality
- **DiffC** (Theis et al., 2022): ~10s/image with custom CUDA kernel, variable BPP across images

### Non-Zero-Shot Methods
- **BPG**: Traditional codec, fast but lower quality
- **PerCo (SD)**: Fine-tuned SD 2.1, strong perceptual quality
- **ILLM, CRDR**: Other learned methods

### Paper's Reported Numbers (Kodak24 512×512)
| Method | PSNR range | LPIPS range | Runtime |
|--------|-----------|-------------|---------|
| Turbo-DDCM | ~19-29 dB | ~0.1-0.8 | ~1.5s |
| DDCM | ~19-29 dB | ~0.1-0.8 | ~65s |
| DiffC | ~19-30 dB | ~0.1-0.6 | ~10-30s |
| PSC | ~18-27 dB | ~0.2-0.7 | ~300s |

## Evaluation Protocol

### Datasets
- **Kodak24**: 24 images, 512×512, center-cropped
- **DIV2K**: High-resolution dataset, center-cropped to 768×768

### Procedure
1. For each test image, compress using Turbo-DDCM at multiple BPP levels (controlled by $M$ values: 5, 8, 12, 17, 23, 30, 37, 45, 55, 65, 85, 105, 125, 145, 200, 275, 350, 500, 700)
2. Decompress to get reconstructed image
3. Compute PSNR, LPIPS, and FID between original and reconstructed
4. Record actual BPP achieved
5. Report runtime for round-trip compression-decompression

### Configuration
- Turbo-DDCM: $T=20$, $K=16384$, $C=1$, $M$ varies, $N$ determined by BPP₀ per paper's schedule
- Model: stabilityai/stable-diffusion-2-1-base (for 512×512), stabilityai/stable-diffusion-2-1 (for 768×768)
- Precision: float16

---

# Reproduction Log

### Iteration 1: MiniMax-M2.7
- **Milestone**: `method_runs` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-04-06] - method_runs
- Implemented Turbo-DDCM algorithm: Gaussian codebooks, thresholding-based atom selection (Eq. 13), efficient bit protocol (Section 4.2), compression/decompression pipeline
- Set up evaluation pipeline with PSNR, BPP, and runtime metrics on Kodak24
- Installed PyTorch 2.5.1+cu121, diffusers, transformers, accelerate in /home/user/pkgs
- Downloaded Kodak24 dataset (24 images, 512×512)
- SDXL-base-1.0 available in shared models (~6.9GB)
- Implemented baseline (VAE-only pass) and full Turbo-DDCM method
- Created scoring/reference.json with paper's reported numbers
- Created scoring files: TARGETS.md, CONSTRAINTS.md, DIRECTION.md
- Submitted GPU job for end-to-end verification

</details>

### Iteration 1: MiniMax-M2.7
- **Milestone**: `method_runs` | **Status**: done
- **Working time**: 39m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-04-07] - not_possible
- Container build failed after 10 attempts due to Docker Hub rate limits and registry access issues
- Tried: ubuntu:22.04, nvidia/cuda:12.1.0-runtime-ubuntu22.04, nvcr.io variants, ghcr.io images, quay.io/almalinux/9, rockylinux:9, debian:bookworm-slim
- Implementation (method code, eval pipeline, data) is complete but untested

</details>

### Iteration 2: glm-5.1
- **Milestone**: `none` | **Status**: done
- **Working time**: 14m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-04-07] - not_possible
- Container build failed 15+ times across ALL available OCI registries
- Tried:
  - Docker Hub: ubuntu:22.04, ubuntu:20.04, python:3.12-slim, library/ubuntu:22.04, rockylinux:9, debian:bookworm-slim, nvidia/cuda:12.1.0-runtime-ubuntu22.04 → all return "invalid character 's' after top-level value" (malformed JSON)
  - NVIDIA NGC (nvcr.io): nvidia/cuda:12.1.0-runtime-ubuntu22.04, 11.8.0-runtime-ubuntu22.04, 12.4.1-runtime-ubuntu22.04 → same malformed JSON error
  - GitHub Container Registry (ghcr.io): devcontainers/miniconda:latest, uxlfoundation/oras.artifact-proxy-img → access denied
  - Quay.io: almalinux/9:latest, centos/centos:stream9 → unauthorized
  - Fedora Registry: registry.fedoraproject.org/fedora:latest → malformed JSON
- Implementation complete: Turbo-DDCM algorithm (method/), eval pipeline (eval/), Kodak24 data (data/), all scripts ready
- Packages installed: PyTorch 2.5.1+cu121, diffusers, transformers, accelerate in /home/user/pkgs
- No container registry works — all return malformed JSON responses (registry returning HTML error pages instead of OCI manifests)

</details>

### Iteration 2: glm-5.1
- **Milestone**: `none` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-04-07] - not_possible
- Container build failed 15+ times across ALL available OCI registries
- Tried:
  - Docker Hub: ubuntu:22.04, ubuntu:20.04, python:3.12-slim, library/ubuntu:22.04, rockylinux:9, debian:bookworm-slim, nvidia/cuda:12.1.0-runtime-ubuntu22.04 → all return "invalid character 's' after top-level value" (malformed JSON)
  - NVIDIA NGC (nvcr.io): nvidia/cuda:12.1.0-runtime-ubuntu22.04, 11.8.0-runtime-ubuntu22.04, 12.4.1-runtime-ubuntu22.04 → same malformed JSON error
  - GitHub Container Registry (ghcr.io): devcontainers/miniconda:latest, uxlfoundation/oras.artifact-proxy-img → access denied
  - Quay.io: almalinux/9:latest, centos/centos:stream9 → unauthorized
  - Fedora Registry: registry.fedoraproject.org/fedora:latest → malformed JSON
- Implementation complete: Turbo-DDCM algorithm (method/), eval pipeline (eval/), Kodak24 data (data/), all scripts ready
- Packages installed: PyTorch 2.5.1+cu121, diffusers, transformers, accelerate in /home/user/pkgs
- No container registry works — all return malformed JSON responses (registry returning HTML error pages instead of OCI manifests)

</details>

### Iteration 2: glm-5.1
- **Milestone**: `none` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-04-07] - not_possible
- Container build failed 15+ times across ALL available OCI registries
- Tried:
  - Docker Hub: ubuntu:22.04, ubuntu:20.04, python:3.12-slim, library/ubuntu:22.04, rockylinux:9, debian:bookworm-slim, nvidia/cuda:12.1.0-runtime-ubuntu22.04 → all return "invalid character 's' after top-level value" (malformed JSON)
  - NVIDIA NGC (nvcr.io): nvidia/cuda:12.1.0-runtime-ubuntu22.04, 11.8.0-runtime-ubuntu22.04, 12.4.1-runtime-ubuntu22.04 → same malformed JSON error
  - GitHub Container Registry (ghcr.io): devcontainers/miniconda:latest, uxlfoundation/oras.artifact-proxy-img → access denied
  - Quay.io: almalinux/9:latest, centos/centos:stream9 → unauthorized
  - Fedora Registry: registry.fedoraproject.org/fedora:latest → malformed JSON
- Implementation complete: Turbo-DDCM algorithm (method/), eval pipeline (eval/), Kodak24 data (data/), all scripts ready
- Packages installed: PyTorch 2.5.1+cu121, diffusers, transformers, accelerate in /home/user/pkgs
- No container registry works — all return malformed JSON responses (registry returning HTML error pages instead of OCI manifests)

</details>


---

# Reproduction Milestones

**Current: not_possible**

## Progress Log

### [2026-04-07] - not_possible
- Container build failed 15+ times across ALL available OCI registries
- Tried:
  - Docker Hub: ubuntu:22.04, ubuntu:20.04, python:3.12-slim, library/ubuntu:22.04, rockylinux:9, debian:bookworm-slim, nvidia/cuda:12.1.0-runtime-ubuntu22.04 → all return "invalid character 's' after top-level value" (malformed JSON)
  - NVIDIA NGC (nvcr.io): nvidia/cuda:12.1.0-runtime-ubuntu22.04, 11.8.0-runtime-ubuntu22.04, 12.4.1-runtime-ubuntu22.04 → same malformed JSON error
  - GitHub Container Registry (ghcr.io): devcontainers/miniconda:latest, uxlfoundation/oras.artifact-proxy-img → access denied
  - Quay.io: almalinux/9:latest, centos/centos:stream9 → unauthorized
  - Fedora Registry: registry.fedoraproject.org/fedora:latest → malformed JSON
- Implementation complete: Turbo-DDCM algorithm (method/), eval pipeline (eval/), Kodak24 data (data/), all scripts ready
- Packages installed: PyTorch 2.5.1+cu121, diffusers, transformers, accelerate in /home/user/pkgs
- No container registry works — all return malformed JSON responses (registry returning HTML error pages instead of OCI manifests)

## Stop Justification

Container build is genuinely infeasible due to systemic infrastructure failure affecting ALL available OCI container registries. Every major registry (Docker Hub, nvcr.io, ghcr.io, quay.io, Fedora Registry) either returns malformed JSON responses ("invalid character 's' after top-level value" — indicates registry returning HTML error page or non-JSON content) or denies access. This is not a code issue; the implementation (Turbo-DDCM algorithm, evaluation pipeline, data loading, scripts) is complete and ready to run. Without a working container registry to build the compute environment, no GPU jobs can be submitted.
