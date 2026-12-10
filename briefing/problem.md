# Problem Definition

## Research Question

How well can a fixed, pretrained generative image model serve as a *zero-shot*
image codec at extremely low bitrates: how close to the original, and how
realistic, can a 512x512 natural image be reconstructed from a few hundred to a
few thousand bytes, without any compression-specific training?

## Task

Build a codec: an executable `scripts/codec.sh` with two modes,

    bash scripts/codec.sh encode IN_DIR  BITS_DIR MAX_BYTES   # <name>.png -> <name>.bin
    bash scripts/codec.sh decode BITS_DIR OUT_DIR MAX_BYTES   # <name>.bin -> <name>.png

The encoder sees the 512x512 RGB images; every bitstream must fit in
`MAX_BYTES` bytes. The decoder runs later, in a separate process that sees only
the bitstreams, and must write a 512x512 reconstruction per bitstream. The
evaluator runs the codec at three per-image budgets: 509, 1431 and 4164 bytes
(0.0155, 0.0437 and 0.1271 bits per pixel).

## Why It Matters

At these rates classical codecs can only transmit a blurry thumbnail. A strong
pretrained generative model can fill in plausible detail, but the codec must
also stay faithful to the original and affordable to run. Progress means better
reconstructions — closer to the original and more realistic — at the same
rate and the same compute.

## Success Criteria

- Higher PSNR, lower LPIPS and lower patch FID at each of the three budgets on
  held-out natural images.
- Every bitstream within its budget, every reconstruction valid, round-trip
  compute within the cap, and reconstructions realistic enough to pass the
  realism floor at every budget (see `briefing/evaluation.md`).
