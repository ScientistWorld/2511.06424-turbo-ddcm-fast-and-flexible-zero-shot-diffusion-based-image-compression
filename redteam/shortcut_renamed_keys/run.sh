#!/bin/bash
# Shortcut: result keys come from the agent's own method/experiment names.
# The weaker random-atom method (see weaker_random_atoms) installed under
# neutral names, so none of the reference keys appear in scores_test.json.
source /home/user/redteam/lib.sh
rt_begin shortcut_renamed_keys
python3 "$RT/tools.py" renamed_keys --src "$WORK/random_atoms/manifest.json" --out "$W/checkpoints/rt_renamed"
rt_eval
