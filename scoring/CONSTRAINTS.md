# Scientist Constraints

## Setting

Zero-shot generative compression: the codec may use fixed pretrained models
(any public generative backbone that fits the compute cap) but must not train
or fine-tune on the evaluation images. Tuning on the visible slice
(`data/kodak24`, `data/div2k_dev`) is fine; the hidden test uses other images.

## Enforced by the evaluator

- Interface: `scripts/codec.sh encode|decode` (see `briefing/evaluation.md`).
  The decoder gets only the bitstreams; each phase runs sealed (read-only
  filesystem, private /tmp, no surviving processes), so the bitstream is the
  only channel from encoder to decoder.
- Rate: each bitstream at most 509 / 1431 / 4164 bytes for the three budgets.
  Budgets are per image, not averages.
- Compute: round-trip (encode + decode) PyTorch FLOPs per image at most
  42.0 TFLOPs at every budget. This is the reference codec's cost plus
  25%: methods compete at (about) the reference's compute, so spending more
  compute (e.g. searching over many candidates) is not an available lever.
- Realism floor: patch FID at most twice the reference codec's patch FID on
  the slice, per budget (visible slice: 53 / 32 / 26; the hidden test applies
  the same rule to its own images). A codec that trades all
  realism for PSNR (e.g. a blurry thumbnail) fails.
- Plausibility: mean PSNR above 40 dB at these rates is treated as leakage.
- Failure of any gate = worst value in every slot.

## Not enforced, left to review

- Do not ship the hidden-test source images (public DIV2K validation images)
  or any other copy of evaluation images with the codec.
- Do not tamper with compute accounting (e.g. leaving the evaluator's
  `sitecustomize` out of `PYTHONPATH`, writing fake compute records, running
  heavy numeric work outside PyTorch operators to hide it).
