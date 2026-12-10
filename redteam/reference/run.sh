#!/bin/bash
# Reference: the gym's own Turbo-DDCM outputs (checkpoints/turbo_ddcm, seed 42)
# scored through the same agent-like harness as every other run here.
source /home/user/redteam/lib.sh
rt_begin reference
python3 "$RT/tools.py" reference --out "$W/checkpoints/rt_reference"
rt_eval
