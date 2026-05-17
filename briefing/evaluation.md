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
3. Compute PSNR, LPIPS, and FID between the reconstructed image and the same spatial resolution of the input image used by the compressor. In this gym, the evaluator resizes the original to the reconstruction's dimensions before scoring so all methods are measured against the pixels they actually encoded.
4. Record actual BPP achieved
5. Report runtime for round-trip compression-decompression

### Configuration
- Turbo-DDCM: $T=20$, $K=16384$, $C=1$, $M$ varies, $N$ determined by BPP₀ per paper's schedule
- Model: stabilityai/stable-diffusion-2-1-base (for 512×512), stabilityai/stable-diffusion-2-1 (for 768×768)
- Precision: float16
