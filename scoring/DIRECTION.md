# Research Direction

## Research Problem

Improve zero-shot image compression with pretrained generative models. The goal
is to obtain better low-bitrate reconstructions while keeping bitrate control
predictable and compute cost low.

## Scope

Scientists may explore methods that stay within the zero-shot generative
compression setting:

- better ways to choose compact latent or sampling-side representations;
- improved bitrate allocation and control;
- lower-NFE reconstruction procedures;
- alternative fixed pretrained generative backbones;
- perceptual-quality improvements that do not hide bitrate or compute cost.

## Out of Bounds

- Training or fine-tuning the backbone for compression.
- Replacing the task with a conventional supervised learned codec.
- Changing the dataset, train/test split, or evaluator to make the benchmark
  easier.
- Optimizing wall-clock runtime as a scored metric instead of reporting
  hardware-independent compute.

Future work should make genuine progress on the same problem: practical,
low-bitrate, zero-shot compression using pretrained generative models.
