"""Diagnostic: how often does CUDA initialization fail in a fresh process,
with and without the evaluator's sandbox, run alone or two at a time?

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


def once(sandbox: bool, root: Path) -> str:
    phase = ev.new_phase_dir(root)
    if sandbox:
        cmd = ev.SANDBOX_CMD + [sys.executable, "-I", str(ev.LAUNCHER), str(phase), str(WS), str(PROBE), "encode", "0"]
    else:
        cmd = ["bash", str(PROBE), "encode", str(phase / "in"), str(phase / "out"), "0"]
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    return "ok" if "CUDA_OK" in out else ("fail" if "CUDA_FAIL" in out else "error")


def main():
    n, dest = int(sys.argv[1]), Path(sys.argv[2])
    root = Path(tempfile.mkdtemp(prefix="cuda_probe_", dir=WS / "tmp"))
    res = {}
    for sandbox in (False, True):
        for par in (1, 2):
            with ThreadPoolExecutor(par) as pool:
                outs = list(pool.map(lambda _: once(sandbox, root), range(n)))
            key = f"{'sandbox' if sandbox else 'plain'}_x{par}"
            res[key] = {k: outs.count(k) for k in ("ok", "fail", "error")}
            print(key, res[key], flush=True)
    dest.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
