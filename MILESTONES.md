# Reproduction Milestones

**Current: majority**

## Progress Log

### [2026-05-17 05:48] - none
- Read the paper and inspected the existing partial Turbo-DDCM reproduction.
- Corrected the implementation toward the paper's algorithm: whole-latent top-M atom selection, canonical combination indexing, SDXL latent scaling, and the paper's untransmitted DDIM tail.
- Rebuilt evaluation as a method-agnostic artifact scorer and validated repository structure.
- Submitting a GPU smoke job to test whether the corrected method runs end-to-end.

### [2026-05-17 05:56] - none
- Continued the audit and found the scored reconstruction still bypassed the actual decoder path.
- Fixed deterministic encoder/decoder initial noise, decoder-side codebook regeneration, full-latent shape handling, and streamable deterministic Gaussian dictionary chunks.
- Updated evaluation to report NFE from method artifacts rather than a hardcoded constant.
- `python3 -m py_compile method/turbo_ddcm.py eval/evaluate.py` and `python3 validate.py --compare` pass locally; submitting GPU smoke test before claiming `method_runs`.

### [2026-05-17 06:11] - none
- Reviewed failed GPU job `30047a52-422`: the method produced artifacts, but validation failed and reconstructions were black, so no milestone is claimed.
- Fixed evaluator output to include only metrics defined in `reference.json`.
- Replaced corrupted/noise Kodak24 files with the verified photo dataset from `https://www.r0k.us/graphics/kodak/kodak/` and updated `scripts/download.sh`.
- Moved diffusion scheduler algebra to fp32 and added finite-value checks to catch numerical failures.

### [2026-05-17 06:19] - method_runs
- GPU job `3fbdfda1-028` completed end-to-end and passed `python3 validate.py --compare`.
- Real artifacts were written for one Kodak image at `M=23` and `M=200`, establishing that the method pipeline runs in the packaged environment.
- The outputs were still black and bitrate-insensitive (`7.04` dB at both rates), so this does not support `core_claim`.
- Replaced the unstable posterior-style reverse update with a coarse DDIM/DDCM transition and added per-step selection diagnostics before resubmitting.

### [2026-05-17 06:26] - method_runs
- GPU job `fcb5f491-f46` completed successfully but did not improve the rate-distortion result; both bitrate settings remained at `7.04` dB.
- Selection diagnostics showed `NaN` residual norms and all-zero combination ranks, so the top-M atom search was receiving invalid input.
- Kept the milestone at `method_runs`, moved SDXL VAE encode/decode to fp32, and added finite-value checks for latents, residuals, decoded images, and JSON outputs before resubmitting.

### [2026-05-17 06:31] - core_claim
- GPU job `4f24b32d-8aa` verified the fp32 VAE fix: residual diagnostics are finite and combination ranks are nontrivial.
- On one real Kodak image, the reproduced Turbo-DDCM pipeline improved from `17.07` dB at `0.016` bpp (`M=23`) to `18.42` dB at `0.127` bpp (`M=200`).
- The result supports the core claim at minimum scale: the paper's codebook-controlled diffusion compression produces a bitrate-sensitive reconstruction while remaining in the low-NFE regime.
- Submitting a broader three-image, three-rate validation run to test whether this holds beyond the smoke image.

### [2026-05-17 06:36] - core_claim_plus
- GPU job `386e53bb-3f7` ran three Kodak images at the paper's three bitrate settings and passed validation.
- Mean PSNR increased monotonically with bitrate: `18.82` dB at `0.016` bpp, `20.09` dB at `0.044` bpp, and `21.55` dB at `0.127` bpp.
- The result reproduces the core rate-distortion trend on additional settings, so the milestone advances to `core_claim_plus`.
- Submitting the same three-rate protocol on the full Kodak24 set to strengthen coverage toward the main reported curve.

### [2026-05-17 06:57] - core_claim_plus
- GPU job `bce3aab0-d22` was orphaned with exit code `-9` before the method produced artifacts, so the milestone remains `core_claim_plus`.
- Added incremental manifest writing and unbuffered method execution so future interruptions preserve completed reconstructions and logs.
- Resubmitting the full Kodak24 sweep on a normal GPU node rather than the test queue.

### [2026-05-17 07:26] - core_claim_plus
- GPU job `731d45d4-873` was also orphaned, but incremental writing preserved 58 completed full-sweep artifacts.
- The preserved partial sweep covers all 24 Kodak images for `M=23` and `M=65`, plus 10 images for `M=200`, and still shows monotonic PSNR with bitrate.
- Added resume/skip support so the next job computes only the missing `M=200` artifacts.

### [2026-05-17 07:34] - majority
- GPU job `e740078c-e7e` resumed the preserved full-sweep manifest and completed the missing `M=200` Kodak artifacts.
- The final reusable scorer now covers all three target experiment groups in `scoring/reference.json`: Kodak24 rate-distortion, implementation-independent NFE, and the higher-atom ablation.
- Full Kodak24 mean PSNR increases monotonically with bitrate: `17.74` dB at `0.016` bpp, `18.61` dB at `0.044` bpp, and `19.81` dB at `0.127` bpp.
- Validation with `python3 validate.py --compare` passes on the completed scores.

## Stop Justification
- Reproduction is stopped at `majority`: the core Turbo-DDCM rate-distortion and low-NFE claims are reproduced on the full Kodak24 three-rate protocol, while LPIPS/FID and additional external codec baselines remain future extensions.
