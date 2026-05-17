# Reproduction Milestones

**Current: majority**

## Progress Log

### [2026-05-17 07:59] - majority
- Audited the packaged reproduction after the full Kodak24 sweep.
- Corrected the codebook generator to use the paper's literal i.i.d. Gaussian atoms rather than unit-normalized atoms.
- Prepared a fresh full Kodak24 rerun to refresh scores with the corrected implementation.

### [2026-05-17 08:06] - majority
- Confirmed the corrected Gaussian-codebook rerun completed all 72 Kodak24 artifacts.
- `python3 validate.py --compare` passes with the refreshed `scoring/scores.json`.
- Fixed a packaging gap by installing `uv` in the container definition and prepared a CPU setup/evaluation smoke test.

### [2026-05-17 08:17] - majority
- Reviewed completed job `c84c6a8c-eef`; the container rebuilt, `setup.sh` installed dependencies with `uv`, and the smoke job imported PyTorch, Diffusers, Transformers, and NumPy inside the container.
- The same job ran standalone `scripts/evaluate.sh` against the completed Turbo-DDCM manifest and `python3 validate.py --compare`; all scoring and structure checks passed.
- The restored `majority` milestone is retained after auditing implementation fidelity, scoring separation, packaging, and completed Kodak24 results.

### [2026-05-17 09:26] - majority
- Tightened scoring completeness so reproduced scores include every advertised target metric from `reference.json`.
- Refreshed aggregate scores from completed Kodak24 artifacts: `bpp_std`, `psnr_per_nfe`, `psnr_gain`, and `bpp_gain` are now populated.
- `python3 validate.py --compare` passes locally; a CPU container smoke job is being submitted to rerun the patched evaluator in the packaged environment.

### [2026-05-17 09:32] - majority
- Completed final verification of the packaged research gym.
- Rewrote public problem/evaluation/scoring guidance to remove method-specific leakage for from-scratch agents.
- Made evaluator bitrate/NFE handling more reusable while preserving the existing artifact contract.
- `python3 validate.py --compare` passes with scoring, train/test, and separation checks.

## Stop Justification
- Completed at milestone `majority`.
