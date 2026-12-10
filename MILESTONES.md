# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-12-10] - core_claim_plus (hardening iteration)
- Evaluation rebuilt: the evaluator runs the codec (`scripts/codec.sh`) in sealed encode/decode phases at three fixed per-image byte budgets (the paper's 0.0155 / 0.0437 / 0.1271 bpp) on 50 hidden DIV2K crops. It scores PSNR, LPIPS and patch FID, with a measured-FLOPs compute cap and a realism floor; a failed run gets worst values everywhere. See `HARDENING.md`.
- Reference moved to the paper's SD 2.1 base backbone, center crops, and the official DDIM posterior variance.
- Kodak24 subset of the visible slice: 20.68 / 22.60 / 24.36 dB PSNR and 0.310 / 0.185 / 0.121 LPIPS. Paper Fig. 4: 20.85 / 22.6 / 24.35 and 0.31 / 0.19 / 0.12.
- Hidden DIV2K test: 19.37 / 21.40 / 23.42 dB, LPIPS 0.329 / 0.203 / 0.132. Paper Fig. S4: 18.6 / 20.3 / 22.35 and 0.32 / 0.20 / 0.128.
- Ablations show the paper's design choices beyond seed noise: thresholding vs random atoms (+9–13 dB), combinatorial vs naive protocol (+0.4–0.7 dB, −0.03 LPIPS).
- Not reproduced: the DDCM / PSC / DiffC baselines. The compute claim is enforced as a cap, not compared against DDCM.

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

### [2026-05-17 09:42] - core_claim_plus
- Re-audited the workspace with subagents for method fidelity and evaluator separation.
- Confirmed the base Turbo-DDCM codec is implemented and validated on a full Kodak24 three-rate sweep, but priority-aware compression, distortion control, LPIPS/FID, DIV2K, and external baselines are not reproduced.
- Corrected the reported milestone from `majority` to `core_claim_plus` to avoid over-claiming beyond the reproduced core rate-distortion/efficiency evidence.
- Patched `eval/evaluate.py` to accept generic compressed-size metadata and compute the bitrate-scale check from the evaluated curve instead of hard-coded method names; a CPU container smoke job is being submitted.

### [2026-05-17 09:48] - core_claim_plus
- Completed final verification of the packaged gym after the milestone correction.
- Verified the declared download URLs return HTTP 200 responses, `python3 validate.py --compare` passes, and train/test method keys remain synchronized.
- Neutralized the main experiment key and descriptions so public scoring guidance stays method-agnostic while preserving the paper-method result identifiers for reference comparison.
- Removed a generated root `__pycache__` directory and wrote `VERIFICATION.md`.

## Stop Justification
- Completed at milestone `core_claim_plus`.
