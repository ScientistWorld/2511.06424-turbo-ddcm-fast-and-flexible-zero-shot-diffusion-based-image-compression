# Evaluation Targets

## kodak24_turbo_ddcm

Primary rate-distortion target on Kodak24 at 512x512 resolution. The scorer
reports PSNR and actual BPP for each tested bitrate setting.

## kodak24_efficiency

Constraint target for the paper's speed claim, measured with round-trip
denoiser neural function evaluations rather than wall-clock time so scores are
portable across GPU types. The evaluator recomputes this from the declared
Turbo-DDCM protocol instead of trusting a method-reported value.

## more_atoms_effect

Ablation target checking that higher bitrate settings improve reconstruction
quality. A useful reproduction should not produce a flat PSNR curve across the
tested bitrate range.
