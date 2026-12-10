# Evaluation

`bash scripts/evaluate_train.sh` (visible images) and the hidden test
(`scripts/evaluate_test.sh`, run by the gym with no arguments) use the same
protocol. Both *run your codec*; nothing your code writes is trusted except
bitstream bytes and reconstruction pixels.

## Codec interface

- `scripts/codec.sh` is the method scored under the plain keys. Additional
  codecs `scripts/codec_<name>.sh` are scored too, under `<name>@<key>`.
- Called as `bash <codec> encode IN_DIR BITS_DIR MAX_BYTES`, then
  `bash <codec> decode BITS_DIR OUT_DIR MAX_BYTES`, from the workspace root,
  once per budget, with all images of the slice in one call.
- Input files are `img000.png ...` (opaque names). Write `<name>.bin` per input
  and `<name>.png` (512x512 RGB) per bitstream.
- Between the phases the evaluator deletes the inputs and passes only the
  expected `<name>.bin` files to the decoder. Bitstream size is the file size.

## Isolation

Each phase runs in a sealed sandbox (Linux namespaces) when the machine allows
it: the phase's own directory is the whole of `/tmp`, `$TMPDIR` is
`/tmp/scratch`, `/dev/shm` is private, the workspace and the rest of the
filesystem are read-only, the hidden-test assets are not visible, and every
process the phase starts is killed when it ends. So a codec cannot pass data
from encoder to decoder except through the bitstream. Write scratch files only
to `$TMPDIR`. Compiler caches (`TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`,
`CUDA_CACHE_PATH`) are pointed there; Hugging Face libraries run offline.

## Compute accounting

The evaluator prepends its own directory to `PYTHONPATH`; Python imports its
`sitecustomize` hook at start-up, which counts the floating-point operations
of PyTorch operators (matrix products, convolutions, attention) in every thread
of every Python process of the codec, and logs them when the process exits.
Keep the evaluator's entry first on `PYTHONPATH` and do not start Python with
`-S`, `-I` or `-E`: if no compute record appears, the run fails. Round-trip
(encode + decode) compute per image must stay at or below the cap at every
budget (`COMPUTE_CAP_TFLOPS` in the evaluator: 42.0 TFLOPs per image).

## Metrics (per budget)

- `psnr`: mean per-image PSNR (8-bit RGB) of reconstruction vs original.
- `lpips`: mean per-image LPIPS (AlexNet, TorchMetrics).
- `fid`: FID between 64x64 patches of the reconstructions and of the originals
  (non-overlapping grid plus a half-patch-shifted grid; 113 patches per image).

## Gates — a run that violates any of them fails

A crashed phase, a missing or over-budget bitstream, a missing or malformed
reconstruction, unverifiable compute or compute above the cap, a non-finite
metric, a mean PSNR above 40 dB at any budget (impossible at these rates), an
LPIPS above 1 or FID above 500 (worse than the failure values), or a
patch FID above the realism floor at any budget (`MAX_FID`: twice the reference codec's patch FID on that slice — 53 / 32 / 26 on the visible slice, the same rule on the hidden test's own images; applied to runs over at least 50 images).
A failed run receives the worst value in every scored slot of every
experiment: PSNR 0, LPIPS 1, FID 500. The score file is deleted and replaced by
an all-worst file before anything runs.

## Images

- Train (visible): Kodak24 center-cropped to 512x512 (`data/kodak24`) and 50
  DIV2K validation center crops (`data/div2k_dev`).
- Test (hidden): 50 other 512x512 natural-image crops of the same kind, held
  only by the test evaluator.

## Output

`scoring/scores_{train,test}.json`: `experiments.<name>.results.<key>` with
keys `bpp_0.0155`, `bpp_0.0437`, `bpp_0.1271`, plus `status` (failed, reasons)
and `details` (per-budget measurements, per-image values, compute, bytes).
`--codec PATH` scores a specific codec; `--rescore FILE` re-applies the gates
to saved details; `--limit N` scores only N images (debugging; the realism floor is not
applied below 50 images, where patch FID is biased upward).
