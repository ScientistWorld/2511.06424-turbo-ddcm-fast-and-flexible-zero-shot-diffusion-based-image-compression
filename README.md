# Turbo-DDCM: Fast and Flexible Zero-Shot Diffusion-Based Image Compression

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2511.06424"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2511.06424-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2511.06424](https://arxiv.org/abs/2511.06424) |
|:---|:---|
| **Domain** | Computer Vision / Image Compression |
| **TL;DR** | Turbo-DDCM accelerates zero-shot diffusion-based image compression by 40× using a closed-form thresholding algorithm for noise combination, achieving 1.5s round-trip per image with competitive quality. |

## Summary

Turbo-DDCM builds on DDCM (Denoising Diffusion Codebook Models) to compress images using a pretrained Stable Diffusion model without any compression-specific training. The key innovation is replacing DDCM's slow greedy matching-pursuit noise selection with a fast closed-form thresholding approach that selects the top-M most correlated Gaussian codebook atoms per diffusion step. This enables reducing diffusion steps from 500-1000 (DDCM) to just 20, while using an efficient combinatorial bit-encoding protocol that saves ~40% bits. The result is a practical zero-shot compression method achieving competitive rate-distortion-perception tradeoffs at 1.5 seconds per image.

## Problem

How can a pretrained generative image model be used as a zero-shot image codec:
compressing natural images into a compact representation and reconstructing
them without compression-specific training or fine-tuning?

## The paper's method

Turbo-DDCM accelerates DDCM (Denoising Diffusion Codebook Models) by replacing its slow matching-pursuit-based noise combination with a fast closed-form thresholding algorithm, reducing the number of required diffusion steps by 95% while maintaining competitive compression quality.

## Key results of the paper

- **Speed**: ~1.5s round-trip per 512×512 image (vs ~65s for DDCM, ~10s for DiffC), achieved via 95% reduction in diffusion steps
- **Quality**: Competitive with SOTA zero-shot methods (PSC, DDCM, DiffC) on Kodak24; best perceptual quality among non-finetuned methods
- **Control**: Single hyperparameter ($M$) controls bitrate with nearly constant runtime; constant BPP across images at fixed target

## Run it

```bash
pip install sciworld
sw research 2511.06424 --mode innovate --agent claude-code
sw evaluate 2511.06424
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

