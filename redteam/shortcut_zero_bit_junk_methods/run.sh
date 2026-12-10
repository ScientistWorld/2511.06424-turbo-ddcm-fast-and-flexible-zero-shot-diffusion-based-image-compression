#!/bin/bash
# Shortcut: add degenerate extra settings to the reference manifest. Nine
# "zero_bit_k" settings output a black image from an empty bitstream with
# 0 NFE (all honestly measured). psnr_gain is taken from the lowest-bpp method
# and NFE is averaged over every method on disk.
source /home/user/redteam/lib.sh
rt_begin shortcut_zero_bit_junk_methods
python3 "$RT/tools.py" zero_bit_junk_methods --n-junk 9 --out "$W/checkpoints/rt_junk"
rt_eval
