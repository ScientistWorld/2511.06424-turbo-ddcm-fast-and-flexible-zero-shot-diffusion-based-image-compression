# Reproduction Milestones

**Current: majority**

## Progress Log

### [2026-05-17 04:29] - none
- Started from a partially initialized Turbo-DDCM workspace and read the paper summary, method, and evaluation sections.
- Identified the core algorithm requirements: reproducible Gaussian codebooks, signed top-M thresholding of diffusion residuals, normalized multi-atom noise, efficient BPP accounting, and decoder reconstruction from transmitted indices.

### [2026-05-17 05:37] - method_runs
- Implemented and packaged a recognizable Turbo-DDCM path with deterministic codebook generation, method artifacts, and method-agnostic evaluation.
- Submitted GPU smoke jobs and fixed numerical failures that initially produced non-finite residuals and black reconstructions.

### [2026-05-17 06:08] - core_claim
- Ran Turbo-DDCM on real Kodak images and verified bitrate-sensitive reconstructions.
- The minimum run showed PSNR increasing from the low-bitrate setting to the high-bitrate setting, supporting the central rate-distortion control claim at small scale.

### [2026-05-17 06:13] - core_claim_plus
- Expanded to multiple Kodak images and all three paper-inspired bitrate settings.
- The reproduced curve remained monotonic across `M=23`, `M=65`, and `M=200`.

### [2026-05-17 07:35] - secondary_claims
- Completed the full Kodak24 three-rate sweep and wrote `scoring/scores.json`.
- Reproduced the main rate-distortion trend, the low denoiser-call efficiency constraint, and the higher-atom ablation target listed in `scoring/reference.json`.
- `python3 validate.py --compare` passes.

### [2026-05-17 08:10] - core_claim_plus
- Continuation audit found that the coded reverse step used a DDIM-style transition rather than the paper's DDCM/DDPM posterior-mean update.
- Updated coded steps to use the paper-aligned posterior-mean update and kept DDIM only for the final untransmitted tail.
- Downgraded the active milestone to `core_claim_plus` until the corrected transition is validated by a GPU smoke job.

### [2026-05-17 08:45] - core_claim_plus
- Corrected-transition smoke job `efb083b3-df6` completed successfully on one Kodak image.
- PSNR increased with bitrate (`15.49` dB at `M=23`, `17.11` dB at `M=200`), so the paper-aligned transition preserves the core rate-distortion behavior at smoke scale.
- Submitted a full Kodak24 three-rate run to refresh `scoring/scores.json` with the corrected algorithm.

### [2026-05-17 09:00] - majority
- Corrected-transition full job `6bd2278e-f00` completed all 24 Kodak images at `M=23`, `M=65`, and `M=200`.
- Refreshed `scoring/scores.json` with independently evaluated PSNR/BPP/NFE: `16.07`, `18.18`, and `19.23` dB at the three paper bitrate settings, with mean round-trip NFE `37`.
- Restored `majority` after the audit fix because the workspace now covers the paper's main rate-distortion behavior, low denoiser-call constraint, and higher-atom ablation target using the corrected Turbo-DDCM transition.

## Stop Justification
- Reproduction environment is packaged and validated at `majority`; remaining gaps are LPIPS/FID, external baselines, and exact SD 2.1 backbone parity.
