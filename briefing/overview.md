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
