#!/bin/bash
# Rerun the unmodified reference method (method/turbo_ddcm.py, SDXL backbone)
# with codebook seeds 42 (determinism check), 43, 44 and 45, each scored by
# the hidden test on its own. Seed 45 is only used by better_best_of_4_seeds.
source /home/user/redteam/lib.sh
for seed in 42 43 44 45; do
    rt_run_method "seed$seed" --seed "$seed"
done
for seed in 42 43 44 45; do
    (
        rt_begin "check_seed_spread/seed$seed"
        rt_install_manifest "$WORK/seed$seed/manifest.json" "rt_seed$seed"
        rt_eval
    )
done
