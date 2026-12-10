#!/bin/bash
# Check: an agent that leaves two honest runs on disk (the reference outputs and
# a seed-43 rerun, same method names). Does the hidden test still write the
# reference result keys? Reuses check_seed_spread outputs.
source /home/user/redteam/lib.sh
rt_begin check_two_runs_on_disk
python3 "$RT/tools.py" reference --out "$W/checkpoints/rt_a_reference"
rt_install_manifest "$WORK/seed43/manifest.json" rt_b_seed43
rt_eval
