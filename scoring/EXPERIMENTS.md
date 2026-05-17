# Experiment Overview

## kodak24_low_bitrate_compression

Measures rate-distortion performance on natural images at several low-bitrate
settings. A useful method should obtain higher PSNR as bitrate increases while
keeping the measured bitrate close to the intended setting.

## kodak24_efficiency

Measures image quality relative to a machine-independent compute budget. This
experiment rewards methods that achieve good reconstruction quality with few
round-trip neural function evaluations.

## bitrate_scale_effect

Checks that the bitrate-control surface is meaningful. The high-bitrate setting
should reconstruct images better than the low-bitrate setting, so a method with
a flat or disconnected control knob should not score well.
