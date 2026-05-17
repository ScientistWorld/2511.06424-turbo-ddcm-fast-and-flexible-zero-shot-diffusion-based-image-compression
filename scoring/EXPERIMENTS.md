# Experiment Overview

## kodak24_turbo_ddcm

Tests whether the system can compress natural images across several low-bitrate
settings while improving reconstruction fidelity as more bits are allocated.

## kodak24_efficiency

Checks whether the system reaches the low denoiser-call regime that motivates
the paper's practical speed claim, including both compression-side atom
selection calls and decompression-side sampler calls.

## more_atoms_effect

Verifies that the rate-distortion control knob has a measurable effect, so the
benchmark cannot be satisfied by a bitrate-insensitive reconstruction path.
