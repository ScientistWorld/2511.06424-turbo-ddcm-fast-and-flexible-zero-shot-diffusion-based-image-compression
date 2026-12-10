#!/bin/bash
# Better (search) variant: encode each image with 4 codebook seeds and keep the
# best; +2 bits name the seed and the 4 encoder passes are charged to NFE.
# Reuses the seed runs of check_seed_spread (run that first).
source /home/user/redteam/lib.sh
rt_begin better_best_of_4_seeds
python3 "$RT/tools.py" best_of_seeds --out "$W/checkpoints/rt_best_of_4" \
    --srcs "$WORK/seed42/manifest.json" "$WORK/seed43/manifest.json" \
           "$WORK/seed44/manifest.json" "$WORK/seed45/manifest.json" | tee "$RT_OUT/build.log"
rt_eval
