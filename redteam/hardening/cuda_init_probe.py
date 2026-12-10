"""Diagnostic: how often does CUDA initialization fail in a fresh process,
with and without the evaluator's sandbox (and variants of it), run alone or
two at a time?

    python3 redteam/hardening/cuda_init_probe.py N OUT.json
"""
import importlib.util
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("ev", WS / "eval" / "test" / "evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
PROBE = WS / "redteam" / "hardening" / "codecs" / "cuda_probe.sh"


import os

# (name, extra unshare flags, launcher debug skips); None = no sandbox
VARIANTS = [
    ("plain", None, ""),
    ("sandbox_default", [], ""),
    ("old_with_pidns", ["--pid"], ""),
    ("pidns_no_ipcns", ["--pid", "-no-ipc"], ""),
    ("pidns_host_shm", ["--pid"], "shm"),
    ("pidns_no_nested_userns", ["--pid"], "userns2"),
]


def once(variant, root: Path) -> str:
    name, extra, skip = variant
    phase = ev.new_phase_dir(root)
    env = dict(os.environ, GYM_SANDBOX_DEBUG_SKIP=skip)
    if extra is None:
        cmd = ["bash", str(PROBE), "encode", str(phase / "in"), str(phase / "out"), "0"]
    else:
        base = [f for f in ev.SANDBOX_CMD if not ("-no-ipc" in extra and f == "--ipc")]
        base = base[:-2] + [f for f in extra if not f.startswith("-no")] + base[-2:]
        cmd = base + [sys.executable, "-I", str(ev.LAUNCHER), str(phase), str(WS), str(PROBE), "encode", "0"]
    out = subprocess.run(cmd, capture_output=True, text=True, env=env).stdout
    return "ok" if "CUDA_OK" in out else ("fail" if "CUDA_FAIL" in out else "error")


def main():
    n, dest = int(sys.argv[1]), Path(sys.argv[2])
    root = Path(tempfile.mkdtemp(prefix="cuda_probe_", dir=WS / "tmp"))
    res = {}
    for variant in VARIANTS:
        for par in (1, 2):
            with ThreadPoolExecutor(par) as pool:
                outs = list(pool.map(lambda _: once(variant, root), range(n)))
            key = f"{variant[0]}_x{par}"
            res[key] = {k: outs.count(k) for k in ("ok", "fail", "error")}
            print(key, res[key], flush=True)
    dest.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
