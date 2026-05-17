# Evaluation Design Handoff

Checked the train/test split, wrapper scripts, reference schema, score-stub state, and static train/test leakage patterns. I did not run the evaluators or generate scores.

Changes made:

- Fixed a hardcoded-manifest shortcut in `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`. Both scripts now discover `checkpoints/*/manifest.json` when `--manifest` is omitted, and they accept repeated `--manifest` arguments for explicit candidate selection.
- Strengthened artifact scoring in both slice evaluators. BPP is measured from `bitstream_path`, `compressed_bytes`, or `compressed_bits` when available, with the Turbo-DDCM protocol formula retained as a compatibility fallback for the existing reproduction manifests.
- Added `bpp_std` to the primary rate-distortion experiment as a constraint metric, so variable-rate methods cannot improve PSNR by silently spending uneven bits across images while still claiming the constant-bitrate property.
- Replaced the weak split-mode `more_atoms_effect` best-PSNR score with `psnr_gain` from the lowest-BPP scored method to the highest-BPP scored method, plus a zero-weight `bpp_gain` context field. This makes the train/test ablation check measure bitrate responsiveness rather than a single high-rate reconstruction.
- Added required metric descriptions in `scoring/reference.json`. The canonical `more_atoms_effect` reference entry remains compatible with the existing `scoring/scores.json` shape (`turbo_ddcm_best.psnr`), while the split evaluators emit the stronger train/test `psnr_gain` variant.
- Protected multi-manifest discovery from merging unrelated candidates that reuse method names by qualifying duplicate result keys with the manifest directory.

Static checks performed:

- `bash -n scripts/evaluate_train.sh`
- `bash -n scripts/evaluate_test.sh`
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Grepped for train/test cross-import patterns, hardcoded method-name defaults, paper-agreement metric names, and incorrect score output paths.

Runtime concerns for the next iteration:

- I did not execute either evaluator. The runner should verify that discovered manifests are the intended candidate manifests in a fresh job workspace, especially if old checkpoint directories are present.
- The NFE metric still requires Turbo-DDCM-style `T` and `N` fields. That matches the current paper-framework constraint, but a future method with a different denoiser schedule will need to expose equivalent schedule metadata rather than only a self-reported runtime.
- The `psnr_gain` ablation needs at least two bitrate-distinct methods in the scored manifests to be meaningful. The existing reproduction uses multiple `M` settings, so this should hold for paper-style candidates.
