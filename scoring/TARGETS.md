# Evaluation Targets

Both experiments are measured by running the codec at three per-image byte
budgets on 512x512 natural images; each budget is a result key:
`bpp_0.0155` (509 bytes), `bpp_0.0437` (1431 bytes), `bpp_0.1271` (4164 bytes).

## distortion_at_fixed_rate (weight 0.5)

- `psnr` (higher is better, coefficient 1.0): mean per-image PSNR of the
  decoder's reconstruction against the original.

## perception_at_fixed_rate (weight 0.5)

- `lpips` (lower is better, coefficient 1.0, primary): mean per-image LPIPS
  (AlexNet).
- `fid` (lower is better, coefficient 0.5): patch FID (64x64 patches) between
  reconstructions and originals.

## Constraints (gates, not scored)

Every bitstream within its budget, every reconstruction a valid 512x512 image,
round-trip compute per image at or below the cap (42.0 TFLOPs), patch FID at
or below the realism floor at every budget (twice the reference's patch FID on the slice: 53 / 32 / 26 on the visible slice), mean PSNR at most
40 dB. A run that breaks any of them gets the worst value in every slot.

Paper numbers for comparison are in `scoring/reference.json` (DIV2K 512x512,
Fig. S4; Kodak24 under `_paper_kodak24_*`).
