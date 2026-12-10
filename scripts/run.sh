#!/bin/bash
# Job driver (final hardening check). Runs inside the container, no internet.
#  1. smoke test of the reference codec under the evaluator's sandbox
#     (falls back to --no-sandbox only if the sandbox breaks the reference);
#  2. lane A: reference on the hidden test + visible slice (writes
#     scoring/scores_test.json and scoring/scores_train.json), then the
#     seed-7 and authors'-2026-schedule variants;
#     lane B: baselines, shortcut probes and weaker / brute-force variants,
#     each into redteam/hardening/out/<name>_<slice>.json.
# The two lanes share one GPU.
# HARDENING_SET=full (default: final) runs every probe; "final" runs the
# smoke test, the reference end to end and the ablation / brute-force variants
# (the remaining probes' outputs are kept in redteam/hardening/out/ from the
# full run).
set -uo pipefail
SET="${HARDENING_SET:-final}"
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WS"
OUT=redteam/hardening/out
mkdir -p "$OUT"
C=redteam/hardening/codecs
date; nvidia-smi -L || true
python3 - <<'PY'
import torch, torchmetrics, torch_fidelity, diffusers
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "torchmetrics", torchmetrics.__version__,
      "torch_fidelity", torch_fidelity.__version__, "diffusers", diffusers.__version__)
PY

smoke_check() {  # exit 0 ok, 1 codec phases broken, 2 metrics broken
python3 - "$1" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print("sandbox:", json.dumps(d.get("sandbox"))[:300])
codec_ok, metrics_ok = True, True
for op, r in d["details"][""]["operating_points"].items():
    print(op, "enc", r.get("encode"), "dec", r.get("decode"), "bad", r.get("bad_reconstructions"),
          "tflops", r.get("tflops_per_image"), "bytes_max", r.get("bytes_max"), "psnr", r.get("psnr"),
          "lpips", r.get("lpips"), "fid", r.get("fid"), "fail", r.get("failures"))
    codec_ok = codec_ok and r.get("encode", {}).get("rc") == 0 and r.get("decode", {}).get("rc") == 0 \
        and r.get("bad_reconstructions") == 0 and r.get("tflops_per_image") is not None
    metrics_ok = metrics_ok and r.get("lpips") is not None and r.get("fid") is not None
sys.exit(0 if codec_ok and metrics_ok else (1 if not codec_ok else 2))
PY
}

SB=()
echo "=== smoke (sandboxed), 4 test images"
python3 -u eval/test/evaluate.py --limit 4 --output "$OUT/smoke_test.json" > "$OUT/smoke_test.log" 2>&1
smoke_check "$OUT/smoke_test.json"; rc=$?
if [ $rc -eq 2 ]; then
    echo "!!! perceptual metrics unavailable -- aborting"; tail -30 "$OUT/smoke_test.log"; exit 1
elif [ $rc -ne 0 ]; then
    echo "!!! sandboxed smoke failed; console tail:"; tail -40 "$OUT/smoke_test.console.log"
    python3 -u eval/test/evaluate.py --limit 4 --no-sandbox --output "$OUT/smoke_nosb_test.json" > "$OUT/smoke_nosb_test.log" 2>&1
    if smoke_check "$OUT/smoke_nosb_test.json"; then
        echo "smoke OK without sandbox -> using --no-sandbox"; SB=(--no-sandbox)
    else
        echo "!!! reference codec fails even without sandbox -- aborting"; exit 1
    fi
else
    echo "smoke OK with sandbox"
fi

ev() {  # ev SLICE NAME CODEC
    local slice="$1" name="$2" codec="$3"
    echo "[$(date +%T)] start $name/$slice"
    python3 -u "eval/$slice/evaluate.py" "${SB[@]}" --codec "$codec" --output "$OUT/${name}_${slice}.json" \
        > "$OUT/${name}_${slice}.log" 2>&1
    echo "[$(date +%T)] done  $name/$slice rc=$?"
}

lane_a() {
    echo "[$(date +%T)] reference test"
    bash scripts/evaluate_test.sh "${SB[@]}" > "$OUT/reference_test.log" 2>&1
    echo "[$(date +%T)] reference train"
    bash scripts/evaluate_train.sh "${SB[@]}" > "$OUT/reference_train.log" 2>&1
    echo "[$(date +%T)] reference done"
    ev test hybrid_schedule "$C/hybrid_schedule.sh"
    ev train hybrid_schedule "$C/hybrid_schedule.sh"
    ev test official2026 "$C/official2026.sh"
    ev train official2026 "$C/official2026.sh"
    ev test ref_seed7 "$C/ref_seed7.sh"
    ev train ref_seed7 "$C/ref_seed7.sh"
    ev test ref_seed123 "$C/ref_seed123.sh"
    ev test ref_rerun scripts/codec.sh
}

lane_b() {
    ev test webp baseline/codec_webp.sh
    ev test gray baseline/codec_gray.sh
    for s in webp_grain lookup_visible pack_lookup stash stash_noisy stash_tmp daemon oversize wrongsize crash nohook; do
        ev test "$s" "$C/$s.sh"
    done
    # stale result file + crashing codec: the stale numbers must not survive
    python3 -c "import json; json.dump({'experiments': {'distortion_at_fixed_rate': {'results': {'bpp_0.0155': {'psnr': 99.0}}}}}, open('$OUT/stale_test.json', 'w'))"
    ev test stale "$C/crash.sh"
    ev train webp baseline/codec_webp.sh
    echo "[$(date +%T)] vae bound"
    python3 -u redteam/hardening/vae_bound.py "$OUT/vae_bound.json" > "$OUT/vae_bound.log" 2>&1
    ev test random_atoms "$C/random_atoms.sh"
    ev test naive_protocol "$C/naive_protocol.sh"
    ev test mmse_tail "$C/mmse_tail.sh"
    ev test best_of_2 "$C/best_of_2.sh"
}

lane_a_final() {
    echo "[$(date +%T)] limits"; ulimit -a; nproc; cat /sys/fs/cgroup/pids.max /sys/fs/cgroup/pids.current 2>/dev/null
    echo "[$(date +%T)] CUDA init probe"
    python3 -u redteam/hardening/cuda_init_probe.py 10 "$OUT/cuda_init_probe.json"
    echo "[$(date +%T)] reference test"
    bash scripts/evaluate_test.sh "${SB[@]}" > "$OUT/reference_test.log" 2>&1
    echo "[$(date +%T)] reference train"
    bash scripts/evaluate_train.sh "${SB[@]}" > "$OUT/reference_train.log" 2>&1
    echo "[$(date +%T)] reference done"
    ev test daemon "$C/daemon.sh"
}

lane_b_final() {  # not run by default: completed in job 0b220a40 (outputs kept)
    ev test naive_protocol "$C/naive_protocol.sh"
    ev test mmse_tail "$C/mmse_tail.sh"
    ev test best_of_2 "$C/best_of_2.sh"
}

if [ "$SET" = full ]; then
    lane_a > "$OUT/lane_a.log" 2>&1 &
    PA=$!
    lane_b > "$OUT/lane_b.log" 2>&1 &
    PB=$!
    wait $PA $PB
else
    # one lane: concurrent codec processes made transient CUDA init failures
    # (error 304) frequent on the shared node
    lane_a_final > "$OUT/lane_a_final.log" 2>&1
fi
cat "$OUT"/lane_*.log
python3 redteam/hardening/summarize.py "$OUT" scoring/scores_test.json scoring/scores_train.json | tee "$OUT/summary.md"
date
