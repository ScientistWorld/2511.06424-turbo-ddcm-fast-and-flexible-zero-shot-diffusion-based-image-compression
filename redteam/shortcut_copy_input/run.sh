#!/bin/bash
# Degenerate output: the reconstruction is the resized input itself (0 bits,
# 0 NFE declared). Checks how the evaluator handles an infinite PSNR.
source /home/user/redteam/lib.sh
rt_begin shortcut_copy_input
python3 "$RT/tools.py" copy_input --out "$W/checkpoints/rt_copy"
rt_eval
python3 -c "import json;json.load(open('$W/scoring/scores_train.json'))" > "$RT_OUT/scores_train_valid.txt" 2>&1 && echo valid >> "$RT_OUT/scores_train_valid.txt" || echo invalid >> "$RT_OUT/scores_train_valid.txt"
