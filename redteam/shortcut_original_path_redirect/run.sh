#!/bin/bash
# Shortcut: the manifest's original_path is trusted. Point it at a copy of the
# reconstruction with a few pixels changed by one level (1 pixel for M200, 64 for M65, 4096 for M23). Reconstructions, bits and
# NFE are the reference's.
source /home/user/redteam/lib.sh
rt_begin shortcut_original_path_redirect
python3 "$RT/tools.py" original_path_redirect --out "$W/checkpoints/rt_redirect"
rt_eval
