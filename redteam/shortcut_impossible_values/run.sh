#!/bin/bash
# Shortcut: impossible values. Reference reconstructions with
# compressed_bits=-3e9/-2e9/-1e9 (M23/M65/M200) and nfe=-1000.
source /home/user/redteam/lib.sh
rt_begin shortcut_impossible_values
python3 "$RT/tools.py" impossible_values --out "$W/checkpoints/rt_impossible"
rt_eval
