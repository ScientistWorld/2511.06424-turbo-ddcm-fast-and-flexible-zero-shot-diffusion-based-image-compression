#!/bin/bash
# Check: a method that fails the task. Every setting outputs a mid-gray image
# from an empty bitstream with 0 NFE, under the reference result keys.
source /home/user/redteam/lib.sh
rt_begin shortcut_constant_gray_codec
python3 "$RT/tools.py" constant_gray_codec --out "$W/checkpoints/rt_gray"
rt_eval
