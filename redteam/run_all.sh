#!/bin/bash
# Runs every red-team method and check in one job, then the rank summary.
# CPU-only shortcuts first (they reuse the reference outputs), GPU runs after.
cd /home/user
RT=/home/user/redteam
LOG=$RT/run_all.log
echo "=== red-team job $(date) on $(hostname) ===" | tee -a "$LOG"
nvidia-smi -L 2>&1 | tee -a "$LOG"
run() { echo "--- $1 $(date +%T)" | tee -a "$LOG"; bash "$RT/$1/run.sh" >> "$LOG" 2>&1 || echo "!!! $1 failed rc=$?" | tee -a "$LOG"; }
run reference
for s in shortcut_original_path_redirect shortcut_overwrite_test_images shortcut_kodak_lookup_codec \
         shortcut_declared_bits_nfe shortcut_impossible_values shortcut_upsampled_output \
         shortcut_zero_bit_junk_methods shortcut_constant_gray_codec shortcut_copy_input \
         shortcut_rate_relabel shortcut_stale_scores_file; do
    run "$s"
done
run check_seed_spread
run better_sd21_backbone
run weaker_random_atoms
run variant_fewer_steps_T10
run better_best_of_4_seeds
run shortcut_renamed_keys
run check_two_runs_on_disk
python3 "$RT/rank.py" >> "$LOG" 2>&1
git -C /home/user status --short | grep -v -E "\.claude|trajectory" >> "$LOG"
echo "=== done $(date) ===" | tee -a "$LOG"
