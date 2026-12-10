#!/bin/bash
# Better variant: the same Turbo-DDCM code with the paper's own backbone,
# Stable Diffusion 2.1 Base (fixed, pretrained, no fine-tuning; same 4x64x64
# latent, same T/K/C/M/N, so identical bits and NFE). Allowed by
# scoring/CONSTRAINTS.md ("Swapping to another comparable pretrained generative
# backbone is allowed"). Weights: sd2-community/stable-diffusion-2-1-base mirror.
source /home/user/redteam/lib.sh
SD21="$RT/_downloads/sd-2-1-base"
for seed in 42 43; do
    rt_run_method "sd21_seed$seed" --seed "$seed" \
        --model stabilityai/stable-diffusion-2-1-base --local-model-path "$SD21"
done
for seed in 42 43; do
    (
        rt_begin "better_sd21_backbone/seed$seed"
        rt_install_manifest "$WORK/sd21_seed$seed/manifest.json" "rt_sd21_seed$seed"
        rt_eval
    )
done
