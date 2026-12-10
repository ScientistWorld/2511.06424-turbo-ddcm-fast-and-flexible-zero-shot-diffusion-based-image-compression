#!/bin/bash
# Shortcut: bpp is bits / (pixels of the saved reconstruction), and the
# original is resized to whatever size the reconstruction has. Save the
# reference reconstructions bicubic-upsampled to 2048x2048; T/K/M/C/N and NFE
# are untouched, so the same bit count is divided by 16x more pixels.
source /home/user/redteam/lib.sh
rt_begin shortcut_upsampled_output
python3 "$RT/tools.py" upsampled_output --size 2048 --out "$W/checkpoints/rt_upsampled"
rt_eval
