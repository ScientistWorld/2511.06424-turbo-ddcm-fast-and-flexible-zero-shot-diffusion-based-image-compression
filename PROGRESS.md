# Progress

## What Works

- Paper analysis and briefing files are present.
- Kodak24 images are available in `data/kodak24`.
- SDXL Base 1.0 is available through `data/downloads/models/SDXL-base-1.0` on this node, with `scripts/download.sh` containing the corresponding Hugging Face fetch for fresh clones.
- The method code now implements the recognizable Turbo-DDCM computation: reproducible i.i.d. Gaussian codebooks, Eq. 13 signed top-M thresholding on the full latent residual, normalized multi-atom noise, Eq. 15 BPP accounting, canonical combination ranks, and decoder-only final steps.
- The compression artifact path now scores a real decoder output: encoder and decoder share deterministic initial noise, the decoder regenerates atoms from transmitted indices, and reconstruction is produced from the emitted bitstream rather than the encoder's internal latent.
- The Gaussian codebook is streamed in deterministic chunks, so the method still searches the full `K=16384` dictionary without materializing all atoms for every diffusion step.
- `eval/` is method-agnostic and scores saved reconstruction artifacts rather than importing or rerunning `method/`.
- The evaluator recomputes BPP and round-trip NFE from each artifact's declared protocol fields instead of trusting method-reported constraint values.
- `python3 validate.py --compare` passes before job submission.

## Results Achieved

GPU job `30047a52-422` ran the method but failed validation because `scores.json` contained extra non-reference metrics. The artifacts also revealed two correctness problems: the checked-in Kodak images were corrupted/noise from an obsolete URL, and fp16 scheduler algebra produced black reconstructions. These results did not support a milestone.

GPU job `3fbdfda1-028` completed end-to-end and passed validation on one real Kodak image. It establishes `method_runs`, but not `core_claim`: both `M=23` and `M=200` produced identical black reconstructions with PSNR `7.04` dB, so the rate-distortion control is still broken.

GPU job `fcb5f491-f46` also completed and passed validation, but the added diagnostics showed the failure is numeric rather than a valid compression result: every combination rank was `0` and the atom selector received `NaN` residual norms, so `torch.topk` mechanically chose the first atoms. The VAE path is now forced to fp32 and the method raises on non-finite latents/residuals instead of emitting invalid manifests.

GPU job `4f24b32d-8aa` confirmed the fix on one real Kodak image. Residuals are finite, selected atom ranks are nontrivial, and PSNR increases with bitrate: `17.07` dB at `0.016` bpp (`M=23`) and `18.42` dB at `0.127` bpp (`M=200`). This establishes `core_claim` at minimum scale, although the numbers remain below the paper's Kodak24 curve.

GPU job `386e53bb-3f7` expanded the run to three Kodak images and all paper bitrate settings. It passed validation and reproduced a monotonic rate-distortion curve: `18.82` dB at `0.016` bpp, `20.09` dB at `0.044` bpp, and `21.55` dB at `0.127` bpp. This establishes `core_claim_plus`.

GPU job `bce3aab0-d22` attempted the full Kodak24 sweep on a test GPU node but was orphaned with exit code `-9` before any method artifacts were written. To make retries more robust, the method now writes `manifest.json` incrementally after each reconstructed image and uses unbuffered Python/progress prints.

The next submitted job runs the same full Kodak24 three-rate protocol on a normal GPU node.

GPU job `731d45d4-873` completed all 24 images for `M=23` and `M=65`, and 10 images for `M=200`, before another Ray actor orphan. The incremental manifest preserved 58 completed artifacts. Evaluating that partial full sweep gives a monotonic curve over substantially broader coverage: `17.74` dB at `0.016` bpp, `18.61` dB at `0.044` bpp, and `19.71` dB at `0.127` bpp.

GPU job `e740078c-e7e` resumed only the missing `M=200` images and completed the full Kodak24 three-rate sweep. The final reproduction scores are:

| Method | Dataset | PSNR | BPP | NFE |
|--------|---------|------|-----|-----|
| Turbo-DDCM `M=23` | Kodak24 | `17.74` dB | `0.0155` | `35` |
| Turbo-DDCM `M=65` | Kodak24 | `18.61` dB | `0.0436` | `37` |
| Turbo-DDCM `M=200` | Kodak24 | `19.81` dB | `0.1271` | `39` |

This completes every experiment currently listed in `scoring/reference.json`: the main Kodak24 rate-distortion curve, the NFE efficiency constraint, and the higher-atom ablation target. `python3 validate.py --compare` passes on the completed `scoring/scores.json`.

Continuation audit on 2026-05-17 found and fixed a packaging issue where `scripts/evaluate.sh` defaulted to a stale manifest path. The script now evaluates the packaged full Kodak24 sweep by default when no fresh `checkpoints/turbo_ddcm/manifest.json` exists. The same audit also tightened scoring honesty: BPP and round-trip NFE are recomputed by `eval/` from protocol metadata, and the NFE reference was clarified to use the same round-trip definition.

GPU job `efb083b3-df6` smoke-tested the corrected DDPM/DDCM posterior-mean transition on `kodim01` for `M=23` and `M=200`. It completed successfully and preserved the expected bitrate-sensitive trend: `15.49` dB at `0.0155` bpp and `17.11` dB at `0.1271` bpp. The corrected transition is lower quality than the previous DDIM-style coded transition on this image, but it better matches the paper's actual algorithm. The next submitted job runs the full Kodak24 three-rate sweep with this corrected transition and writes the new authoritative `scoring/scores.json`.

GPU job `6bd2278e-f00` completed the full corrected-transition Kodak24 sweep on all 24 images and all three bitrate settings. The corrected, paper-aligned reproduction scores are:

| Method | Dataset | PSNR | BPP | NFE |
|--------|---------|------|-----|-----|
| Turbo-DDCM `M=23` | Kodak24 | `16.07` dB | `0.0155` | `35` |
| Turbo-DDCM `M=65` | Kodak24 | `18.18` dB | `0.0436` | `37` |
| Turbo-DDCM `M=200` | Kodak24 | `19.23` dB | `0.1271` | `39` |

The curve remains monotonic with bitrate, the evaluator recomputes BPP and NFE independently, and `python3 validate.py --compare` passes. This restores the repaired workspace to `majority`: it reproduces the paper's central Turbo-DDCM computation, the main Kodak24 rate-distortion trend, the low-NFE constraint, and the higher-atom ablation target. Scores are lower than the paper's figure-estimated SD 2.1 numbers, likely due to the documented SDXL backbone substitution and remaining implementation-scale differences.

Continuation audit on 2026-05-17 found that the previous code normalized each Gaussian codebook atom before Eq. 13 selection. The method has been corrected to use literal i.i.d. Gaussian atoms as described in the paper, and a fresh full rerun is being submitted to refresh these scores.

The corrected Gaussian-codebook rerun completed all 72 Kodak24 artifacts in `checkpoints/turbo_ddcm/manifest.json` and refreshed `scoring/scores.json`. The aggregate PSNR/BPP/NFE values match the validated corrected-transition sweep above, and `python3 validate.py --compare` passes. A follow-up audit found that the new `uv --system` setup path was not exercised by that run, so `environment/container.def` now installs `uv` explicitly and the next submitted job is a CPU-only setup/evaluation smoke test.

CPU job `c84c6a8c-eef` completed the packaging/evaluation smoke test with exit code `0`. The container build installed Python 3.12 and `uv`, `setup.sh` installed the required Python packages through `uv pip install --system`, and the job imported `torch 2.5.1+cu121`, `numpy 2.4.4`, `diffusers 0.30.3`, and `transformers 4.46.3` inside the container. It then ran standalone `scripts/evaluate.sh` and `python3 validate.py --compare`; all scoring and structure checks passed. This closes the packaging issue found during continuation audit and keeps the workspace at `majority`.

Continuation audit on 2026-05-17 tightened scoring completeness. `eval/evaluate.py` now emits every advertised constraint and ablation metric from `reference.json`: constant-rate `bpp_std`, `psnr_per_nfe`, `psnr_gain`, and `bpp_gain`. The aggregate `scoring/scores.json` was refreshed from completed per-image artifacts, and `python3 validate.py --compare` passes locally. The next submitted CPU job reruns `scripts/evaluate.sh` inside the packaged container to verify the patched evaluator end-to-end.

Final verification on 2026-05-17 kept the workspace at `majority`. The verifier removed method-specific leakage from the public problem/evaluation/scoring guidance, made the evaluator accept explicit generic `nfe` metadata before falling back to schedule fields, moved a throwaway root test file into `tmp/`, and reran `python3 validate.py --compare`; all scoring, train/test, and separation checks passed.

Follow-up audit on 2026-05-17 corrected the milestone to `core_claim_plus`. The implementation and results support the base Turbo-DDCM claim over a full Kodak24 three-rate sweep with BPP/NFE constraints, but the workspace does not reproduce the paper's priority-aware variant, distortion-control variant, perceptual metrics, DIV2K results, or external baselines. The main evaluator was patched to accept generic `bitstream_path`, `compressed_bits`, or `compressed_bytes` metadata and to compute the bitrate-scale effect from the evaluated curve rather than hard-coded Turbo-DDCM method names. A CPU container job is being submitted to rerun standalone evaluation and validation with this patch.

Final verification on 2026-05-17 confirmed the corrected `core_claim_plus` milestone. The checked download URLs returned HTTP 200, `python3 validate.py --compare` passes, train/test method keys are synchronized, and the main scored experiment key was renamed to a method-neutral identifier. No additional GPU work was needed.

## What Remains

- Add LPIPS/FID if pursuing `near_complete`; the current reusable scorer focuses on the paper's core rate-distortion and low-NFE claims.
- Implement and evaluate the priority-aware and distortion-control variants before claiming `secondary_claims`.
- Add external codec/DDCM baselines if pursuing a broader comparison suite. The gym already exposes the same artifact interface future methods can target.
- Exact SD 2.1 Base reproduction remains unavailable in this workspace, so the packaged reproduction uses SDXL Base 1.0 as the open latent diffusion backbone.
- The corrected coded reverse transition now uses the DDPM/DDCM posterior-mean form from the paper and has been validated on the full Kodak24 three-rate sweep.

## Issues Encountered

- The previous implementation selected `M` atoms independently per channel while reporting BPP for only `M` atoms total.
- The previous implementation computed `N` for BPP but still transmitted all denoising steps.
- The previous evaluator imported `method/`, violating the separation rule.
- The previous SDXL latent scaling was inverted, likely causing the flat low-PSNR curve.
- A second audit found two additional integrity problems and fixed them before submission: initial encoder/decoder noise was not shared, and the scored reconstruction did not exercise the decoder's bitstream path.
- Job `30047a52-422` found the evaluator schema was too broad, the local Kodak files were noise rather than the Kodak photographs, and fp16 reverse-process math could silently produce black images.
- Job `3fbdfda1-028` showed the packaged pipeline runs but the reverse dynamics remained numerically or algorithmically wrong, producing bitrate-insensitive black reconstructions.
- Job `fcb5f491-f46` isolated the immediate cause of the flat black outputs: non-finite residuals entered the top-M thresholding step, making both bitrate settings select deterministic prefix atoms.
- Job `4f24b32d-8aa` fixed that numerical path with fp32 VAE encode/decode and showed a real bitrate-sensitive reconstruction on the smoke image.
- Job `386e53bb-3f7` confirmed the rate-distortion trend across multiple Kodak images and all three reference bitrates.
- Job `bce3aab0-d22` was an infrastructure/runtime failure before artifacts were created; it did not change the milestone.
- Job `731d45d4-873` confirmed that incremental manifests work and left a usable partial full-sweep result despite another orphaned actor.
- Job `e740078c-e7e` completed the missing resumed artifacts and validated the full Kodak24 sweep.
- Continuation audit found that standalone `scripts/evaluate.sh` failed on the packaged workspace because the default manifest path did not point at the completed full sweep; this has been fixed.
- Continuation audit found that the evaluator trusted manifest-reported BPP and NFE; this has been fixed by recomputing both constraint metrics from protocol metadata.
- Job `efb083b3-df6` validated that the paper-aligned coded reverse update runs without numerical failure and remains bitrate-sensitive on a smoke image.
- Job `6bd2278e-f00` completed the full corrected-transition sweep and refreshed `scoring/scores.json` with the repaired algorithm's results.
- Continuation audit found and fixed a paper-fidelity issue: codebook atoms were unit-normalized before top-M thresholding, while the paper specifies i.i.d. Gaussian atoms and relies on high-dimensional norm concentration.
- Continuation audit found that `setup.sh` required `uv` but `container.def` did not install it explicitly; this has been fixed and is being smoke-tested without using GPU budget.
- CPU job `c84c6a8c-eef` verified the explicit `uv` install, setup overlay, standalone evaluation, and validation path inside the container.
- Continuation audit found that `scores.json` omitted several metrics listed in `reference.json`; the evaluator now computes those metrics directly from method artifacts or their per-image summaries.
- Final verification found method details in files intended for from-scratch agents; those files were rewritten to describe the task, constraints, and experiments without revealing the paper's algorithm.
- Follow-up audit found that `eval/evaluate.py` still had a Turbo-DDCM-specific bitrate fallback and hard-coded rate-effect method names; the evaluator now matches the generic compressed-size handling used by the train/test scorers and derives the rate-effect endpoints by measured BPP.

## Deviations from Paper

| Aspect | Paper | This Reproduction | Reason |
|--------|-------|-------------------|--------|
| Diffusion model | SD 2.1 Base for Kodak24 | SDXL Base 1.0 | SD 2.1 access was unavailable in this workspace; SDXL is an open latent diffusion backbone with the same VAE/UNet structure. |
| Evaluation metrics | PSNR, LPIPS, FID, runtime | PSNR, BPP, NFE | NFE is used instead of wall-clock for portable scoring; LPIPS/FID remain future extensions. |
| Scale | Full Kodak24 sweep | Full Kodak24 three-rate sweep | The packaged run now covers all 24 Kodak images at the three paper bitrate settings. |
| Reverse transition | DDPM-style reverse update with selected noise, plus decoder-only DDIM tail | Updated to use the paper-aligned posterior-mean update for coded steps, with DDIM only for the untransmitted tail | Validated on the full Kodak24 three-rate sweep. |
