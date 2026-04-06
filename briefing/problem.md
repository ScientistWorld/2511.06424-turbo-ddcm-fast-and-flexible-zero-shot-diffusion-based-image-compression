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
