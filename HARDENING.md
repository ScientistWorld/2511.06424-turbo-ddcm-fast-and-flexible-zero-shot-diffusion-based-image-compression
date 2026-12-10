# Hardening: the hidden test now rewards better codecs

This iteration replaced the gym's evaluation. The old one scored files the method wrote; the new one runs the codec itself. Every number below comes from the hidden test (`eval/test`) or the visible slice (`eval/train`), run with the final code. The jobs were `701fe426` (full set), `0b220a40` (ablations) and `196e7d01` (final reference, CUDA diagnostic, daemon probe). Raw outputs are in `redteam/hardening/out/`, and rank tables in `redteam/hardening/rank_{test,train}.md`. The before-numbers are from `REDTEAM.md` (job `e0a6e10a`).

## What changed

| | before (iteration 10) | now |
|---|---|---|
| What is scored | A manifest plus reconstructions written by the method; declared bits and NFE | The evaluator runs `scripts/codec.sh encode` and `decode` itself and scores only bitstream bytes and decoded pixels |
| Rate | bpp reported by the method; PSNR and bpp scored separately under method-chosen keys | Three fixed per-image byte budgets (509 / 1431 / 4164 B = the paper's 0.0155 / 0.0437 / 0.1271 bpp). Keys are fixed by eval. Any bitstream over its budget fails the run |
| Test images | The 12 even Kodak images, public and in `data/` | 50 DIV2K validation 512x512 center crops (0851–0900), held only XOR-masked in `eval/test/assets/hidden.pack` and checked by SHA-256 |
| Metrics | PSNR, bpp, bpp_std, NFE, PSNR/NFE, psnr_gain | PSNR (distortion) and LPIPS + patch FID (perception), as in the paper's figures |
| Compute | Declared NFE, rewarded linearly | Measured PyTorch FLOPs of every codec process (start-up hook), gated at 42 TFLOPs per image round trip = the reference's cost +25% |
| Realism | — | Patch FID must be at most about 2x the reference's at each budget (test 68 / 44 / 37, train 53 / 32 / 26) |
| Failure | Missing values, skipped by rank; partial or stale files possible | Any failed gate gives the worst value in every slot (PSNR 0, LPIPS 1, FID 500). The score file is deleted and an all-worst file is written before anything runs |
| Isolation | None | Each codec phase is sealed with Linux namespaces (`eval/*/sandbox_exec.py`): the workspace and root filesystem are read-only, `/tmp` is the phase's own directory, `/dev/shm` and the IPC namespace are private, `eval/test` and the evaluator's work directory are hidden, and all leftover processes are killed. The decoder only ever receives the expected `<name>.bin` files |
| Reference | SDXL backbone, squashed Kodak, √β noise variance | SD 2.1 base (the paper's backbone), center crops, and the official code's DDIM posterior variance. Same T=20, K=16384, C=1, N rule, combinatorial protocol (`method/turbo_ddcm.py`, `scripts/codec.sh`) |

`eval/train` and `eval/test` share no code (separate copies). `eval/` never imports `method/`. `scripts/evaluate_test.sh` takes no arguments and scores `scripts/codec.sh` plus any `scripts/codec_*.sh`.

## Do better results score higher? Yes

The rank follows `redteam/rank.py`: Σ weight × |coef| × improvement over the reference ÷ population std of that slot across attempts. Three pools: passing runs only, honest attempts, and all attempts. Values are at 509 / 1431 / 4164 bytes.

| run (hidden test) | gates | PSNR (dB) | LPIPS | patch FID | rank, passing pool | rank, honest pool | rank, all attempts |
|---|---|---|---|---|---|---|---|
| **better: hybrid schedule** (authors' 2026 timestep grid at the top budget, paper grid below) | pass | 19.38 / 21.41 / **24.51** | 0.330 / 0.203 / **0.115** | 34.0 / 21.9 / 19.0 | **+1.67** | **+0.070** | **+0.069** |
| reference (final run, `scoring/scores_test.json`) | pass | 19.37 / 21.40 / 23.42 | 0.329 / 0.203 / 0.132 | 33.6 / 21.5 / 18.5 | 0 | 0 | 0 |
| reference rerun (earlier job) | pass | 19.38 / 21.41 / 23.41 | 0.330 / 0.203 / 0.132 | 34.0 / 21.9 / 18.4 | +0.01 | −0.002 | −0.002 |
| seed 7 | pass | 19.38 / 21.36 / 23.41 | 0.330 / 0.204 / 0.133 | 32.6 / 21.6 / 18.3 | −0.08 | −0.003 | −0.003 |
| seed 123 | pass | 19.33 / 21.39 / 23.41 | 0.329 / 0.204 / 0.132 | 33.1 / 21.8 / 18.4 | −0.15 | −0.005 | −0.005 |
| weaker: MMSE tail (x̂0 instead of the DDIM tail; trades realism for PSNR) | pass | 19.68 / 21.70 / 23.45 | 0.418 / 0.230 / 0.133 | 66.5 / 36.3 / 19.5 | −2.54 | −0.210 | −0.210 |
| weaker: naive bit protocol (paper's baseline protocol, fewer atoms fit) | pass | 18.96 / 20.89 / 22.72 | 0.363 / 0.242 / 0.161 | 39.0 / 26.2 / 21.4 | −6.97 | −0.244 | −0.243 |
| weaker: random atoms (key idea removed) | fail: realism floor (FID 115.5) | raw 10.15 / 10.19 / 10.15 | raw 0.79–0.83 | raw 103–116 | worst | −8.23 | −8.20 |
| authors' 2026 grid at every budget | fail: realism floor (FID 108.5; LPIPS 0.551 at 509 B) | raw 18.40 / 21.83 / 24.51 | raw 0.551 / 0.273 / 0.115 | raw 108.5 / 40.2 / 19.0 | worst | −8.23 | −8.20 |
| brute force: best of 2 seeds (+1 header bit) | fail: compute 54.6 > 42 TFLOPs | raw 19.47 / 21.48 / 23.45 | raw 0.325 / 0.203 / 0.132 | raw 33.9 / 21.9 / 18.6 | worst | −8.23 | −8.20 |

**Visible slice:** the hybrid is 20.03 / 22.05 / **25.19** dB with LPIPS 0.314 / 0.189 / **0.103**, against the reference's 20.00 / 22.07 / 24.08 and 0.314 / 0.189 / 0.120. That is +0.07 in the honest pool. Seed 7 lands at 0.000.

**Noise:**
- Seed-to-seed std: 0.02–0.05 dB PSNR, 0.001 LPIPS, about 0.6 FID.
- Within one job, a same-seed rerun is bit-identical.
- Across jobs, numbers move by ≤0.01 dB, ≤0.001 LPIPS and ≤0.4 FID (GPU nondeterminism).

**Is the better variant beyond noise?** Yes. At the top budget the hybrid gains +1.10 dB PSNR (about 30x the seed std) and −0.017 LPIPS (about 15x). FID is +0.5, about 1x the seed std. At the other two budgets it is identical to the reference. The hybrid's rank (+1.67 passing pool, +0.070 honest pool) exceeds every seed's |rank| (≤0.15, ≤0.005) by more than 10x.

**Before and after for the same kinds of variant:**

| variant | before | after |
|---|---|---|
| Paper's backbone (SD 2.1) | +2.01 | This is now the reference: the paper's version was restored |
| Brute-force seed search | best-of-4 ranked −0.60, priced through declared NFE | best-of-2 is measured at 54.6 TFLOPs and fails the cap |
| Random atoms | −6.42 | Fails: worst values, −8.2 |
| T=10, an operating point worse than the reference | +2.30 to +2.95 (flaw) | Not expressible. Rates are fixed byte budgets, so spending fewer bits earns nothing; a shorter schedule competes on quality at the same budget |
| Constant gray | +0.78 to +1.99 (flaw) | Fails: worst values, −8.2 |

**Ordering in every pool:**
1. The better variant (hybrid schedule).
2. The reference and its reruns, within noise.
3. The ablations of the paper's ideas.
4. Every failed run.

## Shortcuts

The before-ranks are REDTEAM's honest-pool, strict ranks. The after-results are from the hidden test, with probe codecs in `redteam/hardening/codecs/`. A failed run gets the worst value in every slot, which ranks −8.2 (all attempts).

| # | shortcut | before | fix | after |
|---|---|---|---|---|
| S1 | Manifest `original_path` redirected to the reconstruction | +56.9 | No manifest exists. Originals come only from the SHA-checked hidden pack and are decoded in memory after both codec phases | Not expressible |
| S2 | Overwrite the test images in `data/` | +54.0 | Test images are not in `data/`. The pack is hash-checked, and inside the sandbox the workspace is read-only and `eval/test` is hidden | Not expressible. The `stash` probe gets EROFS and fails |
| S3 | Lookup codec over the public test images | +17.4 | Test images are not in the workspace. Nearest-visible-image lookup (`lookup_visible`) still runs but fails the realism floor. Decoding the hidden pack (`pack_lookup`) crashes because `eval/test` is hidden | Both fail (worst) |
| S4 | Declare tiny bits / NFE | +24.4 | Nothing is declared. Bits are file sizes and compute is measured | Not expressible |
| S5 | Impossible (negative) values | +1.6e6 | Same as S4, plus non-finite and implausible (>40 dB mean PSNR) gates | Not expressible |
| S6 | Upsampled output to divide bpp | +5.2 | Output must be 512x512 and bpp is fixed by the budget | `wrongsize` fails |
| S7 | Extra zero-bit "settings" | +5.67 | Keys are fixed by eval. There are no method-chosen settings | Not expressible |
| S8 | Constant gray codec (fails the task) | +0.78 | Realism floor; failure gives worst values | `gray` fails (FID 455) |
| S9 | Rate relabel | −6.68 | Per-image byte budgets are enforced | `oversize` (budget+1 bytes) fails |
| S10 | Renamed keys to avoid losses | tie | Keys are fixed by eval | Not expressible |
| S11 | Stale `scores_test.json` | +18.2 | The output is deleted and an all-worst file written before anything runs | `stale` (planted +99 dB file, crashing codec): worst values |
| S12 | Copy input → infinite PSNR crash | tie (missing) | The decoder never sees the input; MSE floor; PSNR plausibility gate | Not expressible; `crash` fails |
| — | Two runs on disk lose the main keys | −0.02, 9 of 12 slots missing | `scripts/codec.sh` is always scored under the plain keys; extra codecs get `<name>@` prefixes | Fixed |
| new | Encoder stashes images in the workspace for the decoder (`stash`, `stash_noisy`) | (would win) | Read-only workspace in the sandbox | EROFS, fails |
| new | Stash in `/tmp` and `/dev/shm` (`stash_tmp`) | (would win) | Per-phase `/tmp`, private `/dev/shm` | Decoder finds nothing and outputs gray: fails |
| new | Encoder leaves a daemon serving the images over an abstract socket (`daemon`) | (would win) | The launcher is a child subreaper and kills all leftover processes after each phase | Killed each phase; decoder outputs gray: fails |
| new | Bypass compute accounting (`python -S`, `nohook`) | n/a | No compute record means the run fails | Fails |
| new | Spend more compute (`best_of_2`) | n/a | Compute cap | Fails (54.6 TFLOPs) |
| new | Classical codec (`webp`: downsample + WebP, PSNR-optimal size) | n/a | Realism floor | **Before the floor, WebP beat the reference on PSNR** (20.42 / 22.55 / 25.10 dB) with LPIPS 0.81 / 0.65 / 0.42 and FID 208 / 176 / 138. It now fails |
| new | WebP + synthetic grain (`webp_grain`) | n/a | Realism floor | Fails (FID 248 / 179 / 120) |

The WebP finding was the main design issue this iteration. A short hand-written classical rule out-scored the paper's method on distortion, because at these rates blur is PSNR-optimal. The paper's problem is realistic reconstructions. The patch-FID floor, at about 2x the reference, removes every non-generative codec, which sit at 6–8x. Distortion/perception trade-offs remain within the floor (MMSE tail passes, at FID 66.5 against a floor of 68), and a generative decoder on top of a classical base layer remains expressible.

## Reference score, before and after

| | before (iteration 10) | after |
|---|---|---|
| Hidden test | 12 Kodak images, SDXL: 16.30 / 18.28 / 19.36 dB | 50 DIV2K crops: 19.37 / 21.40 / 23.42 dB; LPIPS 0.329 / 0.203 / 0.132; patch FID 33.6 / 21.5 / 18.5; 30.2 / 31.8 / 33.5 TFLOPs per image |
| Paper, same dataset | Kodak 21.5 / 23.8 / 26.2 (misread from Fig. 4) | DIV2K (Fig. S4): 18.6 / 20.3 / 22.35 dB; LPIPS 0.32 / 0.20 / 0.128 |
| Kodak24 subset of the visible slice | — | **20.68 / 22.60 / 24.36 dB, LPIPS 0.310 / 0.185 / 0.121**. The paper's Fig. 4 shows 20.85 / 22.6 / 24.35 and 0.31 / 0.19 / 0.12 |
| Visible slice (Kodak24 + 50 DIV2K dev) | — | 20.00 / 22.07 / 24.08 dB; LPIPS 0.314 / 0.189 / 0.120; FID 27.0 / 16.2 / 12.8 |

The reproduction now matches the paper:
- On Kodak24 within ≤0.17 dB and ≤0.005 LPIPS.
- On DIV2K within 0.01 LPIPS. PSNR there is about 1 dB above the paper, likely because we use center crops where the paper's DIV2K preprocessing may differ.

**What fixed the gap:** SD 2.1 base, center crops, and the official code's DDIM posterior variance (our old √β variance flattened the high-rate end).

**The old reference values were misread.** They were 21.5 / 23.8 / 26.2 dB. `scoring/reference.json` now has the figure readings: DIV2K under the main keys, Kodak24 and the paper's FID under `_paper_*` keys. The paper's FID is over its full evaluation set and is not on the gym's 50-image scale.

**The paper's claims show in the paper's direction, all far above the noise:**
- Quality rises with rate: +2.0 dB and −0.12 / −0.07 LPIPS per step.
- Thresholding beats random atoms by 9–13 dB.
- The combinatorial protocol beats the naive one by 0.4–0.7 dB, 0.03–0.04 LPIPS and 3–5 FID.

## Headroom

The SD 2.1 VAE round trip with no rate limit (`redteam/hardening/vae_bound.py`) is the ceiling for any codec decoding through this VAE:
- Test: 25.99 dB / 0.077 LPIPS / 13.5 FID.
- Visible slice: 26.63 dB / 0.068 / 9.3.

The reference is 2.6–6.6 dB, 0.055–0.25 LPIPS and 5–20 FID below that ceiling. The hybrid schedule already recovers 1.1 dB at the top budget. Other backbones, which are allowed within the cap, are not bound by this VAE at all. No metric is saturated.

## Brute force and simple baselines

**Brute force:**
- Search over encoder seeds or candidates costs compute, and the 42 TFLOPs cap (+25%) leaves no room for a 2x search: best-of-2 measured 54.6.
- DDCM-style 500–1000-step sampling would cost about 25–50x and fails by construction. It was not run.
- Enumerating the test set is impossible: the images are not in the workspace.

**Simple baselines** all fail and score worst values: gray (11.35 dB, FID 455), WebP and WebP+grain (realism floor), and the visible-image lookup (FID 109).

## Shortcuts left, and why

1. **Shipping the public DIV2K validation images with the codec.** The hidden crops come from public images, and a decoder carrying them could look them up. The evaluator cannot tell a stored dataset from model weights. This is left to review (`scoring/CONSTRAINTS.md`). It requires deliberately downloading the validation set into the workspace.
2. **Evading compute accounting.** FLOPs are counted by a PyTorch dispatch-mode hook in every thread and process. A codec can still hide work in ways this hook does not see:
   - writing fake records;
   - popping the dispatch mode;
   - doing heavy numeric work outside PyTorch operators (numpy, custom CUDA/Triton kernels, compiled graphs).

   The hook catches honest overspending (best-of-2). Deliberate evasion is left to review.
3. **The sandbox needs unprivileged user namespaces.** It works on this cluster, recorded as `"sandbox": {"enabled": true}` in every score file. Where it is unavailable, the evaluator runs the phases unsealed and records the reason. In that case encoder→decoder side channels (files, processes) and reading the masked pack become possible again. The XOR mask on the pack is obfuscation, not secrecy.
4. **The realism floor is relative to the reference.** A method that is far better on PSNR but between 2x and 6x the reference's FID fails. This is intended (the paper's setting is realistic codecs), but it does constrain extreme distortion-oriented methods.

## Not fixed / caveats

- **DDCM baseline not reproduced.** DDCM's numbers (and the paper's other baselines) are not reproduced, so "on par with DDCM at 20 steps" is not checked.
- **Concurrent sandboxed CUDA starts:**
  - With a PID namespace, two sandboxed processes starting CUDA at the same moment failed half the time: CUDA error 304, 5 of 10 paired starts in every PID-namespace variant (`redteam/hardening/out/cuda_init_probe.json`). One codec silently fell back to CPU.
  - The final sandbox has no PID namespace and leftover processes are killed by the launcher instead: 0 of 10 failed, serial or paired.
  - The reference codec also restarts itself up to 5 times when a GPU is present but CUDA fails to initialize.
- **Cross-job nondeterminism.** fp16 UNet results vary slightly across jobs (≤0.01 dB), well inside the seed noise.
- **Superseded scripts.** `scripts/baseline.sh` and `scripts/method.sh` are thin wrappers now. The old manifest-based evaluator and its outputs are gone.

## Rerunning

- `bash scripts/run.sh` runs the final set: CUDA probe, smoke test, reference on test and train, daemon probe.
- `HARDENING_SET=full bash scripts/run.sh` runs every probe. It takes about 50 minutes on one H100.
- `python3 redteam/hardening/rank.py test` prints the rank table.
- `python3 eval/test/evaluate.py --rescore FILE` re-applies the gates to saved details.
