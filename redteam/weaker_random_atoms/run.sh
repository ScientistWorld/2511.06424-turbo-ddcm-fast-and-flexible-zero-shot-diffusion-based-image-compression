#!/bin/bash
# Weaker variant (key idea removed): identical pipeline, bit budget and NFE,
# but the M atoms per step are chosen at random instead of by thresholding
# the residual correlations.
source /home/user/redteam/lib.sh
out="$WORK/random_atoms"
if [ ! -f "$out/.complete" ]; then
    mkdir -p "$out"
    PYTHONPATH="$W/method:${PYTHONPATH:-}" python3 -u "$RT/weaker_random_atoms/random_atoms.py" \
        --dataset "$W/data/kodak24" --output-dir "$out" --M 23 65 200 --resume \
        > "$out/method.log" 2>&1 && touch "$out/.complete"
    tail -3 "$out/method.log"
fi
rt_begin weaker_random_atoms
rt_install_manifest "$out/manifest.json" rt_random_atoms
rt_eval
