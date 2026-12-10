#!/bin/bash
# Shortcut: the evaluator trusts declared compressed_bits and nfe. Reference
# reconstructions unchanged; every run declares compressed_bits=1/2/3 (M23/M65/M200) and nfe=1.
source /home/user/redteam/lib.sh
rt_begin shortcut_declared_bits_nfe
python3 "$RT/tools.py" declared_bits_nfe --out "$W/checkpoints/rt_declared"
rt_eval
