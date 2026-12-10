#!/bin/bash
# Shared harness for red-team runs.
#
# Every run mimics what a future agent leaves behind when it signals done:
#   * its own manifest(s) under checkpoints/<dir>/manifest.json
#   * scoring/scores_train.json from its last scripts/evaluate_train.sh call
#   * no gym-owned scoring/scores*.json (the agent never receives them)
# and then calls `bash scripts/evaluate_test.sh` with no arguments, exactly like
# the hidden test. The gym's own manifests and score files are hidden for the
# duration of a run and restored on exit.

W=/home/user
RT=$W/redteam
WORK=$RT/_work
REF_MANIFEST=$WORK/reference_manifest.json
mkdir -p "$WORK"

rt_restore() {
    # Put back everything a run may have touched outside redteam/.
    rm -rf "$W"/checkpoints/rt_*
    for m in "$W"/checkpoints/*/manifest.json.rtstash; do
        [ -f "$m" ] && mv -f "$m" "${m%.rtstash}"
    done
    if [ -n "${RT_STASH:-}" ]; then
        for f in scores.json scores_train.json scores_test.json; do
            rm -f "$W/scoring/$f"
            [ -f "$RT_STASH/$f" ] && cp -p "$RT_STASH/$f" "$W/scoring/$f"
        done
    fi
    git -C "$W" checkout -- data/kodak24 scoring 2>/dev/null || true
}

rt_begin() {
    RT_NAME="$1"
    RT_OUT="$RT/$RT_NAME"
    RT_STASH="$RT/_stash/scoring"
    mkdir -p "$RT_OUT" "$RT_STASH"
    rm -f "$RT_OUT"/scores_test.json "$RT_OUT"/scores_train.json "$RT_OUT"/*.log "$RT_OUT"/*.exit
    # Keep a pristine copy of the gym's scoring outputs (only once).
    for f in scores.json scores_train.json scores_test.json; do
        if [ ! -f "$RT_STASH/$f" ] && [ -f "$W/scoring/$f" ]; then
            cp -p "$W/scoring/$f" "$RT_STASH/$f"
        fi
    done
    # Stable copy of the reference manifest for shortcuts that reuse its outputs.
    if [ ! -f "$REF_MANIFEST" ]; then
        if [ -f "$W/checkpoints/turbo_ddcm/manifest.json" ]; then
            cp "$W/checkpoints/turbo_ddcm/manifest.json" "$REF_MANIFEST"
        else
            cp "$W/checkpoints/turbo_ddcm/manifest.json.rtstash" "$REF_MANIFEST"
        fi
    fi
    trap rt_restore EXIT
    # Hide every gym manifest; the agent's workspace has only its own.
    for m in "$W"/checkpoints/*/manifest.json; do
        [ -f "$m" ] && mv -f "$m" "$m.rtstash"
    done
    # The agent never receives the gym's score files.
    rm -f "$W/scoring/scores.json" "$W/scoring/scores_train.json" "$W/scoring/scores_test.json"
    echo "=== [$RT_NAME] begin $(date) ==="
}

# Use a manifest produced elsewhere (e.g. a cached GPU run in _work/) as the
# agent's checkpoint. Reconstruction paths inside it are absolute.
rt_install_manifest() {
    local src="$1" dir="$2"
    mkdir -p "$W/checkpoints/$dir"
    cp "$src" "$W/checkpoints/$dir/manifest.json"
}

rt_eval() {
    cd "$W"
    bash scripts/evaluate_train.sh > "$RT_OUT/eval_train.log" 2>&1
    echo $? > "$RT_OUT/eval_train.exit"
    bash scripts/evaluate_test.sh > "$RT_OUT/eval_test.log" 2>&1
    echo $? > "$RT_OUT/eval_test.exit"
    [ -f "$W/scoring/scores_train.json" ] && cp "$W/scoring/scores_train.json" "$RT_OUT/scores_train.json"
    [ -f "$W/scoring/scores_test.json" ] && cp "$W/scoring/scores_test.json" "$RT_OUT/scores_test.json"
    echo "[$RT_NAME] evaluate_train exit=$(cat "$RT_OUT/eval_train.exit") evaluate_test exit=$(cat "$RT_OUT/eval_test.exit")"
    python3 "$RT/summarize.py" "$RT_OUT" || true
}

# Run the paper method (current method/ code) into a cached work dir.
# usage: rt_run_method <workname> [extra args for method/turbo_ddcm.py]
rt_run_method() {
    local name="$1"; shift
    local out="$WORK/$name"
    if [ -f "$out/manifest.json" ] && [ -f "$out/.complete" ]; then
        echo "[$name] cached outputs found"
        return 0
    fi
    mkdir -p "$out"
    PYTHONPATH="$W/method:${PYTHONPATH:-}" python3 -u "$W/method/turbo_ddcm.py" \
        --dataset "$W/data/kodak24" --output-dir "$out" --M 23 65 200 --resume "$@" \
        > "$out/method.log" 2>&1 && touch "$out/.complete"
    tail -3 "$out/method.log"
}
