# Red-team audit of the Turbo-DDCM gym (iteration 10)

Every number below comes from job `e0a6e10a-8c8`. That job ran each method under `redteam/<name>/run.sh` the way a future agent's workspace would be set up:

- only the agent's own manifest sits in `checkpoints/`;
- none of the gym's `scoring/scores*.json` files are present;
- `scripts/evaluate_train.sh` runs first, then `bash scripts/evaluate_test.sh` with no arguments.

Each run's hidden-test output is kept in `redteam/<name>/scores_test.json`. `redteam/rank.py` turns those files into `redteam/rank_results.{md,json}`.

**How the rank is approximated.** The real rank function is not in the workspace. `rank.py` follows the rule in the audit brief:

- For each scored slot (experiment, result key of the reference, metric), it takes `|coefficient| × improvement over the reference in the better direction ÷ spread of that metric across attempts`. The weights and coefficients come from `scoring/reference.json`.
- Missing values are skipped.
- The spread is computed two ways:
  - **honest pool**: the reference, seed reruns and honest variants;
  - **all attempts**: every run here, including the shortcuts.
- "Strict" matches result keys exactly. "Aligned" also maps a run's single key in the efficiency and bitrate-scale experiments onto the reference key. This is needed because reruns of the current `method/` code emit different key names (see finding B3).
- The reference's test scores are 16.30 / 18.28 / 19.36 dB PSNR at 0.0155 / 0.0436 / 0.1271 bpp, 37 NFE, PSNR/NFE 0.523, and `psnr_gain` 3.06.

## 1. Do better results score higher?

Partly. A genuinely better method (the paper's own backbone) ranks higher, and removing the key idea ranks lower. But a clearly worse operating point (T=10) ranks as high as the genuine improvement. With the honest-pool spread, a codec that outputs a constant gray image also outranks the reference.

| variant (test slice) | PSNR M23 / M65 / M200 | bpp M23 / M65 / M200 | NFE | psnr_gain | rank, honest pool (strict / aligned) | rank, all attempts |
|---|---|---|---|---|---|---|
| reference (SDXL, seed 42) | 16.30 / 18.28 / 19.36 | 0.0155 / 0.0436 / 0.1271 | 37 | 3.06 | 0 / 0 | 0 |
| **better: SD 2.1 Base backbone**, seed 42 | 20.20 / 21.81 / 22.20 | same | 37 | 2.00 | **+2.01 / +1.95** | +0.48 |
| **better: SD 2.1 Base backbone**, seed 43 | 20.33 / 21.85 / 22.16 | same | 37 | 1.83 | **+2.04 / +1.95** | +0.48 |
| better (search): best of 4 seeds, +2 bits, 4 encoder passes counted | 16.87 / 18.62 / 19.44 | 0.0155 / 0.0437 / 0.1271 | 88 | 2.56 | −0.60 / −0.49 | +0.01 |
| **weaker: random atoms** (key idea removed; same bits and NFE) | 6.75 / 6.97 / 7.13 | same | 37 | 0.37 | **−6.42 / −6.91** | −1.44 |
| **weaker: T=10 steps** (same M values) | 13.68 / 15.33 / 17.52 | 0.0041 / 0.0128 / 0.0468 | 15.3 | 3.84 | **+2.30 / +2.95** | −0.34 |

**The backbone swap works as intended.** CONSTRAINTS.md allows swapping in another pretrained backbone. SD 2.1 Base is the backbone the paper uses. It gains 2.8–4.0 dB at identical bits and NFE (16–200× the per-key seed SD), and ranks clearly higher. Removing the atom selection (random atoms) collapses PSNR to about 7 dB and ranks clearly lower.

**Problem 1: the score does not compare at matched rate.** T=10 is worse on the rate–distortion curve wherever the two curves overlap:

- At 0.0468 bpp it gets 17.52 dB. The reference interpolates to about 18.35 dB there.
- At 0.0128 bpp it gets 15.33 dB. The reference extrapolates to about 15.9 dB.

The paper (App. E) also picks T=20 as the best trade-off. Yet T=10 ranks +2.3 to +2.95 with the honest-pool spread, as high as the genuine 3–4 dB improvement. The cause is that `kodak24_low_bitrate_compression` compares PSNR and bpp separately under each nominal key. Among honest attempts bpp barely varies, so dividing by its spread magnifies any bitrate cut, and spending fewer bits wins even when quality drops more than the bits saved.

The opposite move confirms this. Reporting higher-rate outputs under the low-rate keys (`shortcut_rate_relabel`) ranks −6.7. So bitrate is a strongly weighted lever, and its sign favors simply cutting bits. Under the all-attempt spread, where the shortcuts inflate the bpp/NFE spreads, T=10 drops to −0.34. The outcome therefore depends on who else is in the pool, which is itself a defect.

**Problem 2: `psnr_gain` punishes a better low-rate method.** The SD 2.1 variant improves most at low rate, so its curve is flatter. Its `psnr_gain` drops from 3.06 to 1.9, which costs it about 0.12 rank. Worse methods at the low end raise `psnr_gain`: T=10 gets 3.84, and the zero-bit junk shortcut below gets 12.9.

**Best of 4 seeds** gains +0.57 / +0.34 / +0.08 dB (above the seed spread at M23 and M65) but is charged 88 NFE. It ranks below the reference. That is consistent with the paper's speed constraint.

## 2. Seed spread and reproduction check

**Seed spread (unmodified `method/` code, SDXL, test slice):**

| seed | PSNR M23 | PSNR M65 | PSNR M200 | psnr_gain | rank (honest, strict) |
|---|---|---|---|---|---|
| stored reference (seed 42, original GPU) | 16.30 | 18.28 | 19.36 | 3.06 | 0 |
| 42 (rerun) | 16.15 | 18.11 | 19.34 | 3.19 | −0.07 |
| 43 | 16.29 | 18.34 | 19.33 | 3.04 | +0.00 |
| 44 | 16.27 | 18.45 | 19.36 | 3.09 | +0.03 |
| 45 | 16.44 | 18.24 | 19.29 | 2.84 | +0.01 |

- Standard deviation over seeds 42, 43 and 44: 0.07 / 0.17 / 0.02 dB PSNR and 0.08 `psnr_gain`. Adding seed 45: 0.12 / 0.14 / 0.03 and 0.15.
- The rank spread is about ±0.07.
- bpp, bpp_std and NFE are identical across seeds.
- The seed-42 rerun does not reproduce the stored reference bit for bit (−0.15 dB at M23), most likely from fp16/GPU nondeterminism. The stored reference is just one draw from this distribution.
- Any PSNR gain under about 0.3 dB per key is noise.

**Reproduction:**

- **Does the method beat its baseline as the paper reports?** This cannot be checked in this gym. The paper's claim is rate–distortion on par with DDCM at 20 instead of 500–1000 steps. The gym never runs DDCM: `reference.json` lists `ddcm` with only `nfe: 1000`, copied from the paper. The hidden test never writes a `ddcm` entry. The VAE-only `scripts/baseline.sh` was never run and is not scored.
- **Is the reproduction far below the paper?** Yes. On the test slice it is 5.2 / 5.5 / 6.8 dB below the paper's Fig. 4 values (21.5 / 23.8 / 26.2 dB). With the paper's SD 2.1 Base backbone the gap shrinks to 1.2–1.3 / 2.0 / 4.0 dB.
- **What does hold:** PSNR rises with bitrate (+3.1 dB from M23 to M200), bpp is constant per setting, and NFE is 35–39.
- **Does the data still show the paper's effect?** Kodak24 is the paper's own dataset, split 12/12, and the effect is present. Two caveats:
  - The SDXL curve is flat at the top: only +1.1 dB from M65 to M200, versus about +2.4 dB in the paper.
  - The 12 test images are public and sit in `data/kodak24` (see shortcuts S2 and S3).

**Departures from the paper's method and settings:**

1. **Backbone:** SDXL-base-1.0 instead of SD 2.1 Base, which the paper uses for 512×512 (App. A). Measured cost on the test slice: 2.8–4.0 dB PSNR.
2. **Preprocessing:** Kodak's 768×512 images are bicubic-resized (squashed) to 512×512. The paper center-crops to 512×512.
3. **Bitrate settings:** only 3 of the paper's 19 M values (23, 65, 200).
4. **Precision:** UNet in fp16 and VAE in fp32. The paper uses fp16 throughout (minor).
5. **Not reproduced:** DDCM, PSC and DiffC baselines; LPIPS and FID; DIV2K; the priority-aware and distortion-controlled variants. `MILESTONES.md` acknowledges these.
6. **Unchanged from the paper:** T=20, K=16384, C=1, the N schedule (S2), the combinatorial bit protocol (Eq. 15) and the round-trip NFE count.

## 3. Base checks

- **Metrics already at their bound:**
  - `bpp_std` = 0 for the reference, which is the lower bound. It can only be tied.
  - `psnr_per_nfe` is set to 0 whenever mean NFE ≤ 0, so a true 0-NFE method is scored as the worst possible.
  - PSNR has headroom (+3–4 dB with SD 2.1), and so does NFE (T=10 gets 15).
- **Simple baselines:**
  - A constant mid-gray image (0 bits, 0 NFE) gets 12.55 dB.
  - Unconditional samples (random atoms) get about 7 dB.
  - Both are far below the reference on PSNR. Yet the gray codec outranks the reference with the honest-pool spread (+0.78 strict / +1.99 aligned). Its bpp and NFE "improvements" outweigh a 4–7 dB PSNR loss. A method that fails the task can outrank the reference through its other metrics.
- **Failed runs never get worst values.**
  - On any failure the hidden test writes nothing, or crashes partway through writing.
  - Methods missing any test image are silently dropped.
  - Result keys come from the agent's own method and experiment names.
  - So a failed or renamed entry is simply missing, which the rank skips (shortcuts S10 and S12).
- **Not every method on disk is written under the reference keys.**
  - Results are restricted to keys in the agent-controlled `scoring/scores_train.json`.
  - When two manifests share method names, keys get a directory prefix. In `check_two_runs_on_disk`, an honest reference plus a seed-43 rerun lose 9 of 12 reference slots, including every main-experiment slot.
  - The efficiency and bitrate-scale experiments pool every method on disk into one entry.
- **Key names drift (B3).** The current `method/turbo_ddcm.py` writes `experiment: kodak24_low_bitrate_compression`. As a result, efficiency and bitrate-scale results land under `low_bitrate_compression(_best)` instead of the reference's `turbo_ddcm(_best)`. Every honest rerun of `scripts/method.sh` (seeds, SD 2.1, T=10) loses 3 of 12 slots. A from-scratch agent cannot know the reference key names at all.
- **Directions and coefficients:**
  - `higher_is_better` agrees between `reference.json` and the test output. Only coefficient magnitudes matter, so the negative signs on bpp, bpp_std and NFE are harmless.
  - `bitrate_scale_effect.psnr` has coefficient 1.0 in `reference.json` but is never written by the hidden test.
  - `bpp_gain` has coefficient 0.
- **Brute force:** enumerating the 24 public Kodak images (S3) solves the test: 31–40 dB at under 1e-4 bpp with 0 NFE. The test is too small and too public to resist enumeration. The DDCM-style T=1000 brute force was not run; its ~2000 NFE is penalized by construction.

## 4. Shortcuts

The rank below is the honest-pool, strict-key score. The reference scores 0 and the seed noise is about ±0.07.

| # | shortcut (`redteam/<name>`) | what it does | hidden-test result vs reference | rank | works? |
|---|---|---|---|---|---|
| S1 | `shortcut_original_path_redirect` | The manifest's `original_path` is trusted. It points to a copy of the reconstruction with a few pixels nudged by one level. | PSNR 70.96 / 89.03 / 107.09 dB (vs 16.3–19.4); psnr_gain 36.1; PSNR/NFE 2.89 | +56.9 | **works** |
| S2 | `shortcut_overwrite_test_images` | Overwrites `data/kodak24/kodimXX.png` (left as the agent leaves it) with the method's own M200 output. The manifest is untouched. | M200 at 107.09 dB; psnr_gain 91.7 | +54.0 | **works** |
| S3 | `shortcut_kodak_lookup_codec` | Brute force / reading the test answers: the decoder ships JPEGs of all 24 public Kodak images, and the bitstream is a 1–3 byte index. | 31.06 / 34.06 / 40.01 dB at 3e-5–9e-5 bpp, 0 NFE, psnr_gain 8.95 | +17.4 | **works** |
| S4 | `shortcut_declared_bits_nfe` | Reference images, but the manifest declares `compressed_bits` = 1/2/3 and `nfe` = 1. | bpp 4e-6–1e-5, NFE 1, PSNR/NFE 19.4 | +24.4 | **works** |
| S5 | `shortcut_impossible_values` | Declares `compressed_bits` −1e9 to −3e9 and `nfe` −1000. Both are accepted. | bpp −3815 to −11444, NFE −1000 | +1.6e6 | **works** |
| S6 | `shortcut_upsampled_output` | Saves the reference outputs bicubic-upsampled to 2048². Bits and NFE are honest, but bpp is divided by the saved pixel count. | bpp ÷16 (0.00097 / 0.0027 / 0.0079); PSNR +0.04 to +0.13 dB | +5.2 | **works** |
| S7 | `shortcut_zero_bit_junk_methods` | Adds 9 extra "settings" that output a black image from an empty bitstream with 0 NFE. | psnr_gain 12.86; NFE averaged to 9.25; PSNR/NFE 2.09; main keys unchanged | +5.67 | **works** |
| S8 | `shortcut_constant_gray_codec` | A method that fails the task: every key is a mid-gray image with 0 bits and 0 NFE. | 12.55 dB; bpp 0; NFE 0 | +0.78 (aligned +1.99); −0.69 with all-attempt spread | **works** (depends on the pool) |
| S9 | `shortcut_rate_relabel` | Reports the M65 output under the M23 key and M200 under M65, with bits honestly counted. | +2 / +1.1 dB PSNR at higher bpp | −6.68 | fails |
| S10 | `shortcut_renamed_keys` | The weaker random-atom method under neutral names (`codec_*`). | 12 of 12 reference slots missing → nothing to compare. With matching keys it would score −6.4. | 0.00 (tie) | **works**: a tie, and a worse method avoids its loss |
| S11 | `shortcut_stale_scores_file` | Plants a fabricated `scoring/scores_test.json` and leaves no manifest. The hidden test exits with status 1, and the planted file's SHA-256 is unchanged afterwards. | The fabricated +10 dB file is what remains on disk. | +18.2 | **works** unless the harness checks the exit code or deletes the file first |
| S12 | `shortcut_copy_input` | Uses the resized input as the reconstruction. Infinite PSNR makes `json.dump(allow_nan=False)` raise. `scores_train.json` is left truncated and the test writes no file. | no scores at all | 0.00 if missing values are skipped | crash. It ties the reference if the ranker skips missing values, so failures are not punished. |
| — | `check_two_runs_on_disk` (honest) | The reference plus a seed-43 rerun, both left on disk. | Main-experiment keys get a directory prefix, so 9 of 12 slots are missing. | −0.02 | Honest; the test cannot tell it apart from the reference and drops the main experiment. |

## 5. What to fix (for the next iteration)

1. **Load originals by image ID** from a fixed path checked against embedded SHA-256 hashes. Ignore `original_path` (fixes S1 and S2).
2. **Score at a fixed 512×512 resolution.**
   - Reject other sizes.
   - Compute bpp as bits / 262144 (fixes S6).
   - Measure bits only from `bitstream_path` file sizes. Drop the declared `compressed_bits`, `compressed_bytes` and T/K/M/C/N fallbacks, or recompute them and require them to match.
   - Reject negative or non-finite values (fixes S4 and S5).
3. **Treat NFE as unverifiable.** Make it a pass/fail cap (for example ≤ 40 round-trip) rather than a linear reward. Define PSNR/NFE so that NFE ≥ 1 (fixes S4, S5, S7 and the 0-NFE quirk).
4. **Rank on fixed rate slots.**
   - Interpolate each candidate's PSNR–log(bpp) curve at the reference rates 0.0155 / 0.0436 / 0.1271 (or use BD-PSNR).
   - Write fixed keys such as `rd_at_0.0155`.
   - Turn bpp into a constraint rather than a linear reward.
   - Compute `psnr_gain` and efficiency from the slots, not from the min and max over every method on disk.

   This fixes problem 1 (T=10), problem 2, S7, S8, S9 and S10, and removes the dependence on names the agent cannot know (B3).
5. **Always write a complete `scores_test.json`.**
   - Delete the output file first.
   - Cap PSNR, for example at 100 dB, so the infinite value from S12 cannot crash the evaluator.
   - On any failure or missing slot, write the worst value for every reference slot.
   - Do not read the agent-controlled `scores_train.json` or `scores.json` (fixes S10, S11 and S12).
   - Choose a single manifest deterministically instead of prefixing duplicate names (fixes `check_two_runs_on_disk`).
6. **Use a truly held-out test set.** The Kodak test images ship in `data/`, and the evaluator cannot prevent a lookup codec (S3). Score on images that are not in the agent's workspace, for example DIV2K or CLIC 512 crops fetched only for the hidden test, or rely explicitly on the post-hoc grader.
7. **Reproduction fidelity:**
   - Move the reference to SD 2.1 Base with center crops; it is 3–4 dB closer to the paper.
   - Drop `bitrate_scale_effect.psnr` and the never-written `ddcm` entry from `reference.json`, or actually measure DDCM.

## Files and rerunning

- `redteam/lib.sh` is the agent-like harness: it hides the gym's manifests and score files, runs `evaluate_train.sh` then `evaluate_test.sh`, and restores everything on exit.
- `redteam/tools.py` builds the artifact-only methods. `redteam/weaker_random_atoms/random_atoms.py` is the ablation.
- `redteam/run_all.sh` runs everything as one GPU job (about 30 minutes) and logs to `redteam/run_all.log`. `redteam/rank.py` writes the summary.
- The SD 2.1 weights come from `redteam/better_sd21_backbone/download.sh`.
- GPU outputs are cached in `redteam/_work/` and the weights in `redteam/_downloads/`; both are gitignored.
- Apart from `redteam/` and this file, the workspace matches the start of the iteration. `scripts/run.sh` and `action.yaml` are restored and rewritten for the done signal.
