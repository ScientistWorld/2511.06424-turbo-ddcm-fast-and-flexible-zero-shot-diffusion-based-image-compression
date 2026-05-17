# Problem Definition

## Research Question

How can a pretrained generative image model be used as a zero-shot image codec:
compressing natural images into a compact representation and reconstructing
them without compression-specific training or fine-tuning?

## Task

Given a fixed pretrained image-generation backbone and an input image, a method
must produce:

- a compressed representation whose size can be measured in bits per pixel;
- a reconstructed image at the encoded spatial resolution;
- metadata needed to compute machine-independent compute cost.

The same evaluation interface must work for any candidate method that writes
the required reconstruction artifacts, whether it follows the reproduced paper
or a new approach in the same problem family.

## Why It Matters

Zero-shot generative compression aims to reuse a strong pretrained image model
as a codec rather than training a dedicated compressor. A useful solution should
make this practical: good reconstructions at very low bitrates, predictable
bitrate control, and substantially fewer expensive model evaluations than slow
iterative baselines.

## Success Criteria

A successful method should:

- reconstruct natural images faithfully at low bitrates;
- improve reconstruction quality as more bits are allocated;
- keep the achieved bitrate predictable across images at the same setting;
- use few neural function evaluations for a round trip;
- avoid compression-specific training or fine-tuning of the backbone.
