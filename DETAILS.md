# Overview

- **Paper ID:** 2511.06424
- **Title:** TURBO-DDCM: FAST AND FLEXIBLE ZERO-SHOT DIFFUSION-BASED IMAGE COMPRESSION
- **Domain:** Computer Vision / Image Compression
- **TL;DR:** Turbo-DDCM accelerates zero-shot diffusion-based image compression by 40× using a closed-form thresholding algorithm for noise combination, achieving 1.5s round-trip per image with competitive quality.

## Short Summary

Turbo-DDCM builds on DDCM (Denoising Diffusion Codebook Models) to compress images using a pretrained Stable Diffusion model without any compression-specific training. The key innovation is replacing DDCM's slow greedy matching-pursuit noise selection with a fast closed-form thresholding approach that selects the top-M most correlated Gaussian codebook atoms per diffusion step. This enables reducing diffusion steps from 500-1000 (DDCM) to just 20, while using an efficient combinatorial bit-encoding protocol that saves ~40% bits. The result is a practical zero-shot compression method achieving competitive rate-distortion-perception tradeoffs at 1.5 seconds per image.

## Key Results

- **Speed**: ~1.5s round-trip per 512×512 image (vs ~65s for DDCM, ~10s for DiffC), achieved via 95% reduction in diffusion steps
- **Quality**: Competitive with SOTA zero-shot methods (PSC, DDCM, DiffC) on Kodak24; best perceptual quality among non-finetuned methods
- **Control**: Single hyperparameter ($M$) controls bitrate with nearly constant runtime; constant BPP across images at fixed target

---

# Problem Definition

## Research Question

How can a pretrained generative image model be used as a zero-shot image codec:
compressing natural images into a compact representation and reconstructing
them without compression-specific training or fine-tuning?

## Task

Given a fixed pretrained image-generation backbone and an input image, a method
must produce:

- a compressed representation whose size can be measured in bits per pixel;
- a reconstructed image at the encoded spatial resolution;
- metadata needed to compute machine-independent compute cost.

The same evaluation interface must work for any candidate method that writes
the required reconstruction artifacts, whether it follows the reproduced paper
or a new approach in the same problem family.

## Why It Matters

Zero-shot generative compression aims to reuse a strong pretrained image model
as a codec rather than training a dedicated compressor. A useful solution should
make this practical: good reconstructions at very low bitrates, predictable
bitrate control, and substantially fewer expensive model evaluations than slow
iterative baselines.

## Success Criteria

A successful method should:

- reconstruct natural images faithfully at low bitrates;
- improve reconstruction quality as more bits are allocated;
- keep the achieved bitrate predictable across images at the same setting;
- use few neural function evaluations for a round trip;
- avoid compression-specific training or fine-tuning of the backbone.

---

# Paper's Method

## Key Contribution

Turbo-DDCM accelerates DDCM (Denoising Diffusion Codebook Models) by replacing its slow matching-pursuit-based noise combination with a fast closed-form thresholding algorithm, reducing the number of required diffusion steps by 95% while maintaining competitive compression quality.

## Approach

### 1. Codebook Generation
For each diffusion timestep $t$, generate a reproducible Gaussian codebook $\mathcal{C}_t = [\mathbf{z}_t^{(1)}, \ldots, \mathbf{z}_t^{(K)}]$ of $K$ i.i.d. Gaussian vectors. Use a shared random seed so both encoder and decoder generate identical codebooks.

### 2. Efficient Multi-Atom Selection (Turbo-DDCM Thresholding)
At each diffusion step, compute the residual $\mathbf{r}_t = \mathbf{x}_0 - \hat{\mathbf{x}}_{0|t}$ between the original image and the denoiser's prediction. Then:
1. Compute inner products $\alpha_i = \langle \mathbf{z}_t^{(i)}, \mathbf{r}_t \rangle$ for all $K$ atoms
2. Select the top $M$ atoms by largest $|\alpha_i|$
3. Assign quantized coefficients: $\pm 1$ (sign of $\alpha_i$, for $C=1$)
4. Construct combined noise: $\mathbf{z}_t^* = \frac{\sum_{i \in \text{TopM}} \text{sign}(\alpha_i) \cdot \mathbf{z}_t^{(i)}}{\text{std}(\cdot)}$

This is a closed-form solution (O(K) + O(K log M)) compared to DDCM's matching pursuit which is O(M·2^C·K·d).

### 3. Diffusion Step
Apply the combined noise in the standard DDPM reverse step:
$\mathbf{x}_{t-1} = \boldsymbol{\mu}_t(\mathbf{x}_t) + \sigma_t \mathbf{z}_t^*$

### 4. Efficient Bit Protocol
Encode the selected $M$ indices using lexicographic ordering of $\binom{K}{M}$ combinations (not $M$ independent indices), saving ~40% bits vs DDCM's naive encoding. BPP formula:
$$\text{BPP} = \frac{(T-N-1) \cdot (\lceil \log_2 \binom{K}{M} \rceil + M \cdot C)}{\text{num\_pixels}}$$

### 5. Final DDIM Steps
At low bitrates, replace the last $N$ steps with DDIM sampling for better perceptual quality.

## Key Parameters
- $T = 20$: number of diffusion steps (vs 500-1000 in DDCM)
- $K = 16384$: codebook size
- $C = 1$: quantization bits (coefficients are $\pm 1$)
- $M$: varies 5-700 to control bitrate
- $N$: 0-5 DDIM steps at end (decreases with bitrate)

## Main Claims
- **Speed**: ~40× faster than DDCM, ~3-10× faster than DiffC; 1.5s round-trip per image
- **Quality**: Competitive with state-of-the-art zero-shot methods (PSC, DDCM, DiffC)
- **Bitrate control**: Single hyperparameter ($M$) controls bitrate with nearly constant runtime

---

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

---

# Reproduction Log

### Iteration 1: MiniMax-M2.7
- **Milestone**: `method_runs` | **Status**: done
- **Working time**: 29m | **GPU**: 0.2h
- **Jobs**: 9 total (6 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-04-17 10:00] - method_runs (restored after environment fixes)
- Verified: Turbo-DDCM algorithm is real (GaussianCodebook, thresholding_select_topM, compute_bpp)
- Verified: environment files correct (container.def, setup.sh, .setup_wrapper.sh)
- Verified: packages pre-installed (5.3GB at /home/user/pkgs)
- Verified: wrapper exits in 0.38s when packages present
- Environment was broken by system reset — previous state confirmed intact

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `majority` | **Status**: done
- **Working time**: 54m | **GPU**: 0.7h
- **Jobs**: 17 total (11 completed, 6 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `majority` | **Status**: done
- **Working time**: 11m | **GPU**: 0.1h
- **Jobs**: 19 total (13 completed, 6 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `majority` | **Status**: done
- **Working time**: 12m | **GPU**: 0.0h
- **Jobs**: 20 total (14 completed, 6 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `majority` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 20 total (14 completed, 6 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `majority` | **Status**: done
- **Working time**: 9m | **GPU**: 0.0h
- **Jobs**: 20 total (14 completed, 6 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `majority` | **Status**: done
- **Working time**: 12m | **GPU**: 0.0h
- **Jobs**: 22 total (16 completed, 6 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `majority` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 22 total (16 completed, 6 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `majority` | **Status**: done
- **Working time**: 15m | **GPU**: 0.0h
- **Jobs**: 22 total (16 completed, 6 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 11m | **GPU**: 0.0h
- **Jobs**: 22 total (16 completed, 6 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 13m | **GPU**: 0.5h
- **Jobs**: 1 total (1 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
