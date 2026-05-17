# Evaluation

## Artifact Contract

Evaluation reads a method-produced manifest and saved reconstructions. Each
manifest entry should identify the original image, reconstruction image, method
key, and enough metadata to measure bitrate and neural function evaluations.

For bitrate, provide one of:

- `bitstream_path`;
- `compressed_bits`;
- `compressed_bytes`;
- protocol metadata from which the evaluator can recompute the bit count.

For compute cost, provide `nfe` when available. Methods with structured
iterative reconstruction schedules may alternatively provide metadata that the
evaluator can convert into round-trip neural function evaluations.

## Metrics

- **PSNR**: higher is better. Measures pixel-level reconstruction fidelity.
- **BPP**: lower is better at fixed quality. Measures compressed size in bits
  per encoded pixel.
- **BPP standard deviation**: lower is better. Measures whether bitrate remains
  consistent across images for one nominal setting.
- **NFE**: lower is better. Counts neural function
  evaluations for compression plus decompression; this replaces wall-clock
  speed so scores are portable across hardware.
- **PSNR per NFE**: higher is better. Captures quality achieved per model call.
- **PSNR gain across bitrate settings**: higher is better. Checks that the
  bitrate control surface has a real effect.

The paper also reports perceptual metrics such as LPIPS and FID. They are not
part of the current gym score, which focuses on the reproduced core
rate-distortion and compute-efficiency claims.

## Dataset

The primary benchmark is Kodak24 at 512 by 512 resolution. The train/test split
uses alternating Kodak image IDs: odd-numbered images for the visible train
slice and even-numbered images for the held-out test slice.

## Evaluation Procedure

1. Run a candidate method to produce reconstructions and a manifest.
2. Run `scripts/evaluate.sh` for the full Kodak24 score.
3. Run `scripts/evaluate_train.sh` for visible split feedback.
4. Run `scripts/evaluate_test.sh` for the held-out split.
5. Compare `scoring/scores.json` with `scoring/reference.json` using
   `python3 validate.py --compare`.

The evaluator scores the saved outputs only. It does not import the reproduced
method implementation and does not rerun the compression algorithm internally.
