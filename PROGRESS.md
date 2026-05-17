# Progress

## What Works

- Paper analysis and briefing files are present.
- Kodak24 images are available in `data/kodak24`.
- SDXL Base 1.0 is available through `data/downloads/models/SDXL-base-1.0` on this node, with `scripts/download.sh` containing the corresponding Hugging Face fetch for fresh clones.
- The method code now implements the recognizable Turbo-DDCM computation: reproducible Gaussian codebooks, Eq. 13 signed top-M thresholding on the full latent residual, normalized multi-atom noise, Eq. 15 BPP accounting, canonical combination ranks, and decoder-only final steps.
- The compression artifact path now scores a real decoder output: encoder and decoder share deterministic initial noise, the decoder regenerates atoms from transmitted indices, and reconstruction is produced from the emitted bitstream rather than the encoder's internal latent.
- The Gaussian codebook is streamed in deterministic chunks, so the method still searches the full `K=16384` dictionary without materializing all atoms for every diffusion step.
- `eval/` is method-agnostic and scores saved reconstruction artifacts rather than importing or rerunning `method/`.
- `python3 validate.py --compare` passes before job submission.

## Results Achieved

GPU job `30047a52-422` ran the method but failed validation because `scores.json` contained extra non-reference metrics. The artifacts also revealed two correctness problems: the checked-in Kodak images were corrupted/noise from an obsolete URL, and fp16 scheduler algebra produced black reconstructions. These results did not support a milestone.

GPU job `3fbdfda1-028` completed end-to-end and passed validation on one real Kodak image. It establishes `method_runs`, but not `core_claim`: both `M=23` and `M=200` produced identical black reconstructions with PSNR `7.04` dB, so the rate-distortion control is still broken.

The next submitted job reruns the same one-image smoke test after replacing the reverse transition with a stable coarse DDIM/DDCM update and adding selection diagnostics to the manifest.

## What Remains

- Run the corrected method on GPU and inspect `scoring/scores.json`.
- If the new smoke run yields a meaningful bitrate-sensitive PSNR curve, expand to more Kodak24 images to support `core_claim`.
- Add LPIPS only after PSNR/BPP/NFE are stable; the current minimum scorer focuses on the core rate-distortion and efficiency claims.

## Issues Encountered

- The previous implementation selected `M` atoms independently per channel while reporting BPP for only `M` atoms total.
- The previous implementation computed `N` for BPP but still transmitted all denoising steps.
- The previous evaluator imported `method/`, violating the separation rule.
- The previous SDXL latent scaling was inverted, likely causing the flat low-PSNR curve.
- A second audit found two additional integrity problems and fixed them before submission: initial encoder/decoder noise was not shared, and the scored reconstruction did not exercise the decoder's bitstream path.
- Job `30047a52-422` found the evaluator schema was too broad, the local Kodak files were noise rather than the Kodak photographs, and fp16 reverse-process math could silently produce black images.
- Job `3fbdfda1-028` showed the packaged pipeline runs but the reverse dynamics remained numerically or algorithmically wrong, producing bitrate-insensitive black reconstructions.

## Deviations from Paper

| Aspect | Paper | This Reproduction | Reason |
|--------|-------|-------------------|--------|
| Diffusion model | SD 2.1 Base for Kodak24 | SDXL Base 1.0 | SD 2.1 access was unavailable in this workspace; SDXL is an open latent diffusion backbone with the same VAE/UNet structure. |
| Evaluation metrics | PSNR, LPIPS, FID, runtime | PSNR, BPP, NFE for the minimum run | NFE is used instead of wall-clock for portable scoring; LPIPS/FID can be added after the method is verified. |
| Scale | Full Kodak24 sweep | Initial one-image smoke job | The smoke job tests correctness before spending the full GPU budget. |
