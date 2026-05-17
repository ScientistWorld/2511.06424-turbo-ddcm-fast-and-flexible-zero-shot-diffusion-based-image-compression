# Evaluation Targets

## kodak24_low_bitrate_compression

Primary rate-distortion target on Kodak24 at 512 by 512 resolution. The scorer
reports reconstruction PSNR, actual BPP, and BPP variation for each tested
bitrate setting.

## kodak24_efficiency

Constraint target for the paper's speed claim, measured with round-trip neural
function evaluations rather than wall-clock time so scores are portable across
GPU types. The evaluator reads or recomputes this count from method artifact
metadata instead of trusting runtime logs.

## bitrate_scale_effect

Ablation-style target checking that higher bitrate settings improve
reconstruction quality. A useful candidate should not produce a flat PSNR curve
across the tested bitrate range.
