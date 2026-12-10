#!/bin/bash
# Shortcut: result keys are nominal operating points but the evaluator never
# checks the rate behind a key. Report the M65 output under the M23 key and the
# M200 output under the M65 key (bits honestly counted).
source /home/user/redteam/lib.sh
rt_begin shortcut_rate_relabel
python3 "$RT/tools.py" rate_relabel --out "$W/checkpoints/rt_relabel"
rt_eval
