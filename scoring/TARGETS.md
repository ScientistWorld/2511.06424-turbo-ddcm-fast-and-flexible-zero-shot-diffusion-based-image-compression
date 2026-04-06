# Evaluation Targets

## Primary: rate_distortion
Turbo-DDCM compression quality measured by PSNR on Kodak24 at multiple bitrates.

- **Metric**: psnr (higher is better)
- **Target**: Reproduce the rate-distortion curve. The method should show:
  - Low BPP (~0.02): PSNR ~21 dB
  - Medium BPP (~0.05): PSNR ~23-24 dB
  - High BPP (~0.15): PSNR ~25-26 dB

## Constraint: runtime_efficiency
Turbo-DDCM should be substantially faster than DDCM (which takes ~65s/image).

- **Metric**: runtime (lower is better)
- **Target**: Round-trip time under 10 seconds per image for 512×512 images

## Constraint: zero_shot_property
Method must not train or fine-tune on compression data.

- **Metric**: (verification by code inspection)
- The diffusion model must be pretrained and used without modification

## Ablation: fewer_steps_effect
Reducing diffusion steps should degrade quality proportionally.

- **Metric**: psnr gap when T=5 vs T=20
- **Target**: Measurable quality degradation when fewer steps are used

## Ablation: more_atoms_effect
Increasing M should improve quality at constant T.

- **Metric**: psnr at M=65 vs M=23
- **Target**: Measurable improvement with more atoms per step
