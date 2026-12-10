# Experiments

## distortion_at_fixed_rate

Establishes how faithful a zero-shot generative codec can be at a fixed rate:
the decoder's reconstruction is compared pixel by pixel (PSNR) with the
original, at three per-image budgets from 0.0155 to 0.1271 bits per pixel on
held-out 512x512 natural images. Rate, compute and realism are held fixed by
the evaluator, so a higher value means a genuinely better codec rather than a
different operating point.

## perception_at_fixed_rate

Establishes how perceptually close and how realistic the reconstructions are
at the same budgets: LPIPS measures perceptual distance to the original image,
patch FID measures whether the reconstructions are distributed like real image
content. Together with the distortion experiment it captures the
rate-distortion-perception claim: good fidelity and realism at once, not one
bought by sacrificing the other.
