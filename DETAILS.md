# Overview

The gym asks for a zero-shot image codec built on a fixed pretrained
generative image model. The evaluator runs the codec on 512x512 natural images
at three fixed per-image byte budgets (0.0155, 0.0437, 0.1271 bpp) and scores
distortion (PSNR) and perception (LPIPS, patch FID) of what the decoder
reconstructs from the bitstream alone, under a fixed round-trip compute cap
and a realism floor.

- `briefing/problem.md`: the task and the codec interface.
- `briefing/evaluation.md`: protocol, isolation, compute accounting, gates.
- `briefing/method.md`: the reference codec shipped in this workspace.
- `scoring/`: targets, constraints, direction, reference numbers.

---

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

---

# Reference Method

`scripts/codec.sh` runs `method/turbo_ddcm.py`, a reproduction of Turbo-DDCM
(arXiv 2511.06424) on Stable Diffusion 2.1 base (`data/downloads/models/sd-2-1-base`).

- Latent DDIM sampling with T = 20 steps on the paper's uniform grid. At each
  coded step the noise is a combination of M atoms from a K = 16384 Gaussian
  codebook (seeded, shared by encoder and decoder): the encoder keeps the M
  atoms with the largest |inner product| with the residual x0 - x0_hat(t)
  and their signs; the injected noise is that sign combination, normalized.
- The last N steps are noise-free DDIM steps that cost no bits (the paper's
  rule for N as a function of rate).
- The (atom set, signs) of each step are coded with the paper's combinatorial
  protocol: ceil(log2 C(K, M)) + M bits per step (colexicographic ranking).
- For each budget the codec picks the largest M whose bitstream fits:
  M = 23 / 65 / 200 (N = 4 / 2 / 0) for 509 / 1431 / 4164 bytes.

Options (environment variables read by `method/turbo_ddcm.py`):
`TURBO_DDCM_SEED`, `TURBO_DDCM_SCHEDULE` (`paper` | `official2026` — the
authors' later non-uniform timestep grid), `TURBO_DDCM_SELECTION`
(`threshold` | `random`), `TURBO_DDCM_PROTOCOL` (`combinatorial` | `naive`),
`TURBO_DDCM_TAIL` (`ddim` | `mmse`), `TURBO_DDCM_BEST_OF` (encoder-side seed
search; costs compute).

---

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

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 54m | **GPU**: 1.7h
- **Jobs**: 7 total (4 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
