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
