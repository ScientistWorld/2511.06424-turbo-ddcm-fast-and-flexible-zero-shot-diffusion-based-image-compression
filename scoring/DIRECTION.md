# Research Direction

## Research Problem

Improve zero-shot image compression with pretrained generative models at
extremely low bitrates: better fidelity (PSNR) and perceptual quality (LPIPS,
patch FID) at fixed per-image byte budgets, at about the same compute.

## Scope

- how to choose and code the transmitted information (what is sent, and how
  bits are spent across the generation process);
- entropy coding / bit protocols that fit more information into the budget;
- sampling schedules and bit-free refinement at the decoder;
- different pretrained backbones within the compute cap;
- trading distortion against perception within the realism floor.

## Out of Bounds

- Training or fine-tuning on evaluation images; shipping evaluation images.
- Gaining by breaking the protocol: exceeding budgets, using more compute than
  the cap, passing information outside the bitstream.

## Expected Better Results

At every budget: higher PSNR, lower LPIPS and lower patch FID than the
reference codec on the hidden test, with all gates passing.
