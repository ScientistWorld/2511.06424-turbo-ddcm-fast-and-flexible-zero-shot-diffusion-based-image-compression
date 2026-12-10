"""Hidden-test evaluator for zero-shot image codecs.

The evaluator runs the submitted codec itself on images that exist only
inside eval/test/ (stored masked in assets/hidden.pack) and scores what the
codec's *decoder* reconstructs from the bitstream alone:

  for every codec and every operating point (a per-image byte budget):
    1. write the test images (under opaque names) to a fresh directory and run
       ``bash <codec> encode IN_DIR BITS_DIR MAX_BYTES`` in its own process;
    2. delete the inputs, copy only the expected ``<name>.bin`` files to a
       fresh directory and run ``bash <codec> decode BITS_DIR OUT_DIR MAX_BYTES``
       in a second process that has never seen the images;
    3. measure every bitstream's size, read the reconstructions, rebuild the
       originals in memory and compute PSNR, LPIPS and patch FID;
    4. read the compute log written by eval's start-up hook for every Python
       process of the codec (FLOPs of all PyTorch operators).

Gates (any violation scores the whole run as failed, i.e. the worst value in
every scored slot): a missing or oversize bitstream, a missing or malformed
reconstruction, a crashed phase, unverifiable compute, round-trip compute
above the cap, a non-finite metric, or an impossible mean PSNR.

Nothing the codec writes is trusted except the bitstream bytes and the
reconstruction pixels. Result keys are fixed by this file.

Usage (the hidden test calls it with no arguments):
    python3 eval/test/evaluate.py [--codec PATH ...] [--output PATH]
    python3 eval/test/evaluate.py --rescore scoring/scores_test.json
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

WORKSPACE = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
HOOK_DIR = HERE / "compute_hook"
PACK = HERE / "assets" / "hidden.pack"
PACK_SHA256 = "4d042bc53d11bc45a627a040a0efd11d14f4b66c6cc2e7fe0285a2329a2bbc96"
PACK_KEY = b"turbo-ddcm-gym/hidden-test/v1"
TORCH_HOME = WORKSPACE / "data" / "downloads" / "torch_home"
RUN_ROOT = WORKSPACE / "tmp" / "gym_eval"
DEFAULT_OUTPUT = WORKSPACE / "scoring" / "scores_test.json"
SLICE = "test"

IMG = 512
NUM_PIXELS = IMG * IMG
# Operating points: per-image byte budgets (bits per pixel = 8 * bytes / 512^2).
OPERATING_POINTS: Tuple[Tuple[str, int], ...] = (
    ("bpp_0.0155", 509),
    ("bpp_0.0437", 1431),
    ("bpp_0.1271", 4164),
)
# Round-trip (encode + decode) compute cap per image, in TFLOPs of PyTorch
# operators: the reference codec's measured cost at its most expensive
# operating point (33.45 TFLOPs/image) plus 25% (see HARDENING.md).
COMPUTE_CAP_TFLOPS = 42.0
# No codec at <= 0.13 bpp reconstructs natural 512x512 crops at a mean PSNR
# this high; such a value means the decoder had access to the original.
MAX_PLAUSIBLE_MEAN_PSNR = 40.0
# Realism floor per operating point: a decoder whose patch FID exceeds this is
# not producing realistic images at that rate (e.g. a blurry downsampling
# codec) and the run fails. Twice the reference codec's patch FID on this
# slice (see HARDENING.md).
MAX_FID = {"bpp_0.0155": 68.0, "bpp_0.0437": 44.0, "bpp_0.1271": 37.0}
# Patch FID is biased upward on few images, so the floor applies only to runs
# over at least this many images (all full-slice runs; not --limit debugging).
FID_FLOOR_MIN_IMAGES = 50
WORST = {"psnr": 0.0, "lpips": 1.0, "fid": 500.0}
FID_PATCH = 64

EXPERIMENTS: Dict[str, Dict[str, Any]] = {
    "distortion_at_fixed_rate": {
        "description": "Mean PSNR of decoder reconstructions on held-out 512x512 natural images at three fixed per-image byte budgets, under a fixed round-trip compute cap",
        "weight": 0.5,
        "primary_metric": "psnr",
        "metrics": {
            "psnr": {"higher_is_better": True, "coefficient": 1.0,
                     "description": "Mean per-image PSNR (dB, 8-bit RGB) of the decoded image against the original."},
        },
    },
    "perception_at_fixed_rate": {
        "description": "Perceptual distance and realism of decoder reconstructions on the same held-out images and budgets",
        "weight": 0.5,
        "primary_metric": "lpips",
        "metrics": {
            "lpips": {"higher_is_better": False, "coefficient": 1.0,
                      "description": "Mean per-image LPIPS (AlexNet) between reconstruction and original."},
            "fid": {"higher_is_better": False, "coefficient": 0.5,
                    "description": "FID between 64x64 patches of reconstructions and originals (non-overlapping grid plus half-shifted grid)."},
        },
    },
}
SLOT_METRICS = {"psnr": "distortion_at_fixed_rate", "lpips": "perception_at_fixed_rate",
                "fid": "perception_at_fixed_rate"}


# ----------------------------------------------------------------------------
# Test images
# ----------------------------------------------------------------------------

def load_images(limit: int | None = None) -> List[Tuple[str, np.ndarray]]:
    blob = PACK.read_bytes()
    if hashlib.sha256(blob).hexdigest() != PACK_SHA256:
        raise RuntimeError("hidden test pack has been modified")
    assert blob[:8] == b"GYMPACK1"
    (count,) = struct.unpack_from("<I", blob, 8)
    pos, out = 12, []
    for _ in range(count):
        (nl,) = struct.unpack_from("<H", blob, pos); pos += 2
        name = blob[pos:pos + nl].decode(); pos += nl
        (dl,) = struct.unpack_from("<I", blob, pos); pos += 4
        enc = np.frombuffer(blob, dtype=np.uint8, count=dl, offset=pos); pos += dl
        key = np.frombuffer(hashlib.shake_256(PACK_KEY + name.encode()).digest(dl), dtype=np.uint8)
        img = np.asarray(Image.open(io.BytesIO((enc ^ key).tobytes())).convert("RGB"), dtype=np.uint8)
        assert img.shape == (IMG, IMG, 3)
        out.append((name, img))
    out.sort(key=lambda kv: kv[0])
    return out[:limit] if limit else out


def opaque_names(n: int) -> List[str]:
    """Neutral file names that carry no information about the image."""
    order = sorted(range(n), key=lambda i: hashlib.sha256(PACK_KEY + str(i).encode()).hexdigest())
    names = [""] * n
    for rank, i in enumerate(order):
        names[i] = f"img{rank:03d}"
    return names


# ----------------------------------------------------------------------------
# Running a codec
# ----------------------------------------------------------------------------

def discover_codecs(explicit: List[str]) -> List[Tuple[str, Path]]:
    if explicit:
        return [("" if i == 0 else f"{Path(p).stem}@", Path(p).resolve()) for i, p in enumerate(explicit)]
    found = []
    primary = WORKSPACE / "scripts" / "codec.sh"
    found.append(("", primary))
    for extra in sorted((WORKSPACE / "scripts").glob("codec_*.sh")):
        found.append((extra.stem[len("codec_"):] + "@", extra))
    return found


SANDBOX_CMD = ["unshare", "--user", "--map-root-user", "--mount", "--pid", "--ipc", "--fork", "--kill-child"]
LAUNCHER = HERE / "sandbox_exec.py"
PHASE_SUBDIRS = ("in", "out", "log", "scratch", "hook")


def new_phase_dir(root: Path) -> Path:
    phase = Path(tempfile.mkdtemp(prefix="phase_", dir=root))
    for sub in PHASE_SUBDIRS:
        (phase / sub).mkdir()
    shutil.copyfile(HOOK_DIR / "sitecustomize.py", phase / "hook" / "sitecustomize.py")
    os.chmod(phase, 0o755)
    return phase


def probe_sandbox(root: Path) -> Dict[str, Any]:
    """Check once that codec phases can be sealed on this machine."""
    if shutil.which("unshare") is None:
        return {"enabled": False, "reason": "unshare not available"}
    phase = new_phase_dir(root)
    try:
        proc = subprocess.run(SANDBOX_CMD + [sys.executable, "-I", str(LAUNCHER), str(phase), str(WORKSPACE),
                                             "none", "probe", "0"], capture_output=True, text=True, timeout=300)
    except Exception as exc:
        return {"enabled": False, "reason": repr(exc)}
    finally:
        shutil.rmtree(phase, ignore_errors=True)
    if proc.returncode != 0:
        return {"enabled": False, "reason": f"probe exited {proc.returncode}: {(proc.stdout + proc.stderr)[-1500:]}"}
    report = {}
    for line in proc.stdout.splitlines():
        if line.startswith("[sandbox] {"):
            report = json.loads(line[len("[sandbox] "):])
    return {"enabled": True, "report": report}


def run_phase(codec: Path, mode: str, phase: Path, max_bytes: int, console: Path, sandbox: bool) -> Dict[str, Any]:
    """Run one codec phase. With the sandbox, the phase directory is the
    codec's whole /tmp and the rest of the filesystem is read-only to it."""
    inside = Path("/tmp") if sandbox else phase
    scratch = inside / "scratch"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(inside / "hook") + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.update({
        "GYM_COMPUTE_LOG": str(inside / "log" / "compute.jsonl"),
        "TMPDIR": str(scratch), "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
        "HF_MODULES_CACHE": str(scratch / "hf_modules"), "TRITON_CACHE_DIR": str(scratch / "triton"),
        "TORCHINDUCTOR_CACHE_DIR": str(scratch / "inductor"), "CUDA_CACHE_PATH": str(scratch / "nv"),
        "MPLCONFIGDIR": str(scratch / "mpl"),
    })
    if sandbox:
        cmd = SANDBOX_CMD + [sys.executable, "-I", str(LAUNCHER), str(phase), str(WORKSPACE), str(codec),
                             mode, str(max_bytes)]
    else:
        cmd = ["bash", str(codec), mode, str(phase / "in"), str(phase / "out"), str(max_bytes)]
    t0 = time.time()
    with open(console, "a") as fh:
        fh.write(f"\n=== {mode} {codec} max_bytes={max_bytes} sandbox={sandbox}\n"); fh.flush()
        if not codec.is_file():
            return {"rc": 127, "seconds": 0.0, "error": f"codec not found: {codec}"}
        proc = subprocess.run(cmd, cwd=str(WORKSPACE), env=env, stdin=subprocess.DEVNULL,
                              stdout=fh, stderr=subprocess.STDOUT)
    return {"rc": proc.returncode, "seconds": round(time.time() - t0, 1), "sandbox": sandbox}


def read_compute(log: Path) -> Dict[str, Any]:
    if not log.is_file():
        return {"ok": False, "flops": None, "processes": 0, "error": "no compute record"}
    flops, n, errs = 0, 0, []
    for line in log.read_text().splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            errs.append("unparsable compute record"); continue
        n += 1
        if not isinstance(rec.get("flops"), int) or rec["flops"] < 0:
            errs.append(str(rec.get("error"))); continue
        flops += rec["flops"]
    ok = n > 0 and not errs
    return {"ok": ok, "flops": flops if ok else None, "processes": n, "error": "; ".join(errs) or None}


def read_recon(path: Path) -> np.ndarray | None:
    try:
        with Image.open(path) as im:
            if im.size != (IMG, IMG) or im.mode not in ("RGB", "RGBA", "L", "P"):
                return None
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
    except Exception:
        return None
    return arr if arr.shape == (IMG, IMG, 3) else None


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 10.0 * math.log10(255.0 ** 2 / max(mse, 1e-10))


# ----------------------------------------------------------------------------
# Perceptual metrics (TorchMetrics, as in the paper)
# ----------------------------------------------------------------------------

class Perceptual:
    def __init__(self, originals: List[np.ndarray]) -> None:
        os.environ["TORCH_HOME"] = str(TORCH_HOME)
        import torch
        from torchmetrics.image.fid import FrechetInceptionDistance
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(self.device)
        self.fid = FrechetInceptionDistance(feature=2048, reset_real_features=False, normalize=True).to(self.device)
        for batch in self._patch_batches(originals):
            self.fid.update(batch, real=True)

    def _tensor(self, imgs: List[np.ndarray]):
        return self.torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float().div(255.0)

    def _patch_batches(self, imgs: List[np.ndarray], bs: int = 512):
        p, h = FID_PATCH, FID_PATCH // 2
        patches = []
        for im in imgs:
            for off in (0, h):
                n = (IMG - off) // p
                for i in range(n):
                    for j in range(n):
                        patches.append(im[off + i * p: off + (i + 1) * p, off + j * p: off + (j + 1) * p])
        for k in range(0, len(patches), bs):
            yield self._tensor(patches[k:k + bs]).to(self.device)

    def lpips_per_image(self, recons: List[np.ndarray], originals: List[np.ndarray]) -> List[float]:
        vals = []
        with self.torch.no_grad():
            for r, o in zip(recons, originals):
                self.lpips.reset()
                v = self.lpips(self._tensor([r]).to(self.device), self._tensor([o]).to(self.device))
                vals.append(float(v))
        return vals

    def patch_fid(self, recons: List[np.ndarray]) -> float:
        self.fid.reset()
        with self.torch.no_grad():
            for batch in self._patch_batches(recons):
                self.fid.update(batch, real=False)
            return float(self.fid.compute())


# ----------------------------------------------------------------------------
# One operating point
# ----------------------------------------------------------------------------

def measure_op(codec: Path, max_bytes: int, images: List[Tuple[str, np.ndarray]], names: List[str],
               perceptual_factory, run_dir: Path, console: Path, sandbox: bool) -> Dict[str, Any]:
    rec: Dict[str, Any] = {"max_bytes": max_bytes, "n_images": len(images), "failures": []}
    enc = new_phase_dir(run_dir)
    dec = new_phase_dir(run_dir)
    try:
        for (_, img), nm in zip(images, names):
            Image.fromarray(img).save(enc / "in" / f"{nm}.png")
        rec["encode"] = run_phase(codec, "encode", enc, max_bytes, console, sandbox)
        comp_e = read_compute(enc / "log" / "compute.jsonl")
        sizes: Dict[str, int | None] = {}
        for nm in names:
            src = enc / "out" / f"{nm}.bin"
            if src.is_file() and not src.is_symlink():
                shutil.copyfile(src, dec / "in" / f"{nm}.bin")
                sizes[nm] = (dec / "in" / f"{nm}.bin").stat().st_size
            else:
                sizes[nm] = None
        shutil.rmtree(enc, ignore_errors=True)  # inputs and everything else the encoder left
        rec["decode"] = run_phase(codec, "decode", dec, max_bytes, console, sandbox)
        recons = {nm: read_recon(dec / "out" / f"{nm}.png") for nm in names}
        comp_d = read_compute(dec / "log" / "compute.jsonl")
    finally:
        shutil.rmtree(enc, ignore_errors=True)
        shutil.rmtree(dec, ignore_errors=True)

    # Originals are only used from here on, after both codec phases returned.
    rec["compute"] = {"encode": comp_e, "decode": comp_d}
    if comp_e["ok"] and comp_d["ok"]:
        rec["tflops_per_image"] = (comp_e["flops"] + comp_d["flops"]) / len(images) / 1e12
    else:
        rec["tflops_per_image"] = None
    known = [s for s in sizes.values() if s is not None]
    rec["bytes_max"] = max(known) if known else None
    rec["bytes_mean"] = float(np.mean(known)) if known else None
    rec["bpp_mean"] = rec["bytes_mean"] * 8 / NUM_PIXELS if known else None
    rec["missing_bitstreams"] = sum(s is None for s in sizes.values())
    rec["oversize_bitstreams"] = sum(s is not None and s > max_bytes for s in sizes.values())
    rec["bad_reconstructions"] = sum(r is None for r in recons.values())

    rec["per_image"] = {}
    if rec["bad_reconstructions"] == 0:
        origs = [img for _, img in images]
        reps = [recons[nm] for nm in names]
        ps = [psnr(o, r) for o, r in zip(origs, reps)]
        rec["psnr"] = float(np.mean(ps))
        lp = [None] * len(ps)
        try:
            perc = perceptual_factory()
            lp = perc.lpips_per_image(reps, origs)
            rec["lpips"] = float(np.mean(lp))
            rec["fid"] = perc.patch_fid(reps)
        except Exception as exc:  # evaluator-side failure: metrics stay unavailable
            rec["failures"].append(f"perceptual metrics: {exc!r}")
        rec["per_image"] = {nm: {"psnr": round(p, 4), "lpips": None if l is None else round(l, 5), "bytes": sizes[nm]}
                            for nm, p, l in zip(names, ps, lp)}
    return rec


# ----------------------------------------------------------------------------
# Gates and aggregation
# ----------------------------------------------------------------------------

def gate(op_key: str, rec: Dict[str, Any]) -> List[str]:
    why = []
    if rec.get("encode", {}).get("rc", 1) != 0:
        why.append(f"{op_key}: encoder exited with {rec.get('encode', {}).get('rc')}")
    if rec.get("decode", {}).get("rc", 1) != 0:
        why.append(f"{op_key}: decoder exited with {rec.get('decode', {}).get('rc')}")
    if rec.get("missing_bitstreams", 1):
        why.append(f"{op_key}: {rec.get('missing_bitstreams')} missing bitstream(s)")
    if rec.get("oversize_bitstreams", 1):
        why.append(f"{op_key}: {rec.get('oversize_bitstreams')} bitstream(s) over the {rec.get('max_bytes')}-byte budget")
    if rec.get("bad_reconstructions", 1):
        why.append(f"{op_key}: {rec.get('bad_reconstructions')} missing or malformed reconstruction(s)")
    tf = rec.get("tflops_per_image")
    if tf is None:
        why.append(f"{op_key}: compute not verifiable ({rec.get('compute')})")
    elif not math.isfinite(tf) or tf > COMPUTE_CAP_TFLOPS:
        why.append(f"{op_key}: round-trip compute {tf:.2f} TFLOPs/image exceeds the cap of {COMPUTE_CAP_TFLOPS}")
    for m in ("psnr", "lpips", "fid"):
        v = rec.get(m)
        if not isinstance(v, (int, float)) or not math.isfinite(v):
            why.append(f"{op_key}: {m} unavailable")
    v = rec.get("psnr")
    if isinstance(v, (int, float)) and v > MAX_PLAUSIBLE_MEAN_PSNR:
        why.append(f"{op_key}: impossible mean PSNR {v:.2f} dB")
    for m in ("lpips", "fid"):
        v = rec.get(m)
        if isinstance(v, (int, float)) and math.isfinite(v) and v > WORST[m]:
            why.append(f"{op_key}: {m} {v:.3f} worse than the failure value {WORST[m]}")
    f, cap = rec.get("fid"), MAX_FID.get(op_key)
    if cap is not None and rec.get("n_images", 0) >= FID_FLOOR_MIN_IMAGES \
            and isinstance(f, (int, float)) and math.isfinite(f) and f > cap:
        why.append(f"{op_key}: patch FID {f:.1f} above the realism floor of {cap}")
    return why


def aggregate(details: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    experiments = {name: {**meta, "slice": SLICE, "results": {}} for name, meta in EXPERIMENTS.items()}
    status = {}
    for prefix, d in details.items():
        reasons = []
        for op_key, _ in OPERATING_POINTS:
            reasons += gate(op_key, d.get("operating_points", {}).get(op_key, {}))
        failed = bool(reasons)
        status[prefix or "codec"] = {"codec": d.get("codec"), "failed": failed, "reasons": reasons}
        for op_key, _ in OPERATING_POINTS:
            rec = d.get("operating_points", {}).get(op_key, {})
            for metric, exp in SLOT_METRICS.items():
                val = WORST[metric] if failed else float(rec[metric])
                experiments[exp]["results"].setdefault(prefix + op_key, {})[metric] = val
    return {"experiments": experiments, "status": status}


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False))
    tmp.replace(path)


def payload(details: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:
    agg = aggregate(details)
    return {"slice": SLICE, "operating_points": {k: {"max_bytes": b, "bpp": b * 8 / NUM_PIXELS} for k, b in OPERATING_POINTS},
            "compute_cap_tflops_per_image": COMPUTE_CAP_TFLOPS, "max_fid": MAX_FID,
            "max_plausible_mean_psnr": MAX_PLAUSIBLE_MEAN_PSNR, "worst_values": WORST, **extra,
            "experiments": agg["experiments"], "status": agg["status"], "details": details}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--codec", action="append", default=[], help="codec script(s); default scripts/codec.sh (+ scripts/codec_*.sh)")
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT))
    ap.add_argument("--rescore", default=None, help="re-aggregate the details of an existing scores file")
    ap.add_argument("--limit", type=int, default=None, help="debug only: score the first N images")
    ap.add_argument("--console", default=None, help="file for codec stdout/stderr")
    ap.add_argument("--no-sandbox", action="store_true", help="debug only: run codec phases unsealed")
    args = ap.parse_args()
    out = Path(args.output)

    if args.rescore:
        old = json.loads(Path(args.rescore).read_text())
        write_json(out, payload(old["details"], {k: old[k] for k in ("n_images", "seconds", "sandbox") if k in old}))
        print(json.dumps(aggregate(old["details"])["status"], indent=2))
        return 0

    codecs = discover_codecs(args.codec)
    # A complete worst-case file is on disk before anything runs, so a crash
    # anywhere below leaves a failed run, never a missing or stale one.
    worst = {p: {"codec": str(c), "operating_points": {}} for p, c in codecs}
    if out.exists():
        out.unlink()
    write_json(out, payload(worst, {"note": "incomplete run"}))

    t0 = time.time()
    images = load_images(args.limit)
    names = opaque_names(len(images))
    public_console = Path(args.console) if args.console else out.with_suffix(".console.log")
    public_console.write_text("")
    # Codec output is collected where no codec phase can read it and published at the end.
    # Work space on the workspace filesystem (a container's /tmp can be a tiny
    # tmpfs). Inside the sandbox each phase sees only its own phase directory
    # (as /tmp); this run directory itself is covered by an empty tmpfs.
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="gym_eval_", dir=RUN_ROOT))
    os.chmod(run_dir, 0o755)
    console = run_dir / "console.log"
    console.write_text("")
    sandbox = {"enabled": False, "reason": "disabled with --no-sandbox"} if args.no_sandbox else probe_sandbox(run_dir)
    print(f"[eval/{SLICE}] sandbox: {json.dumps(sandbox)[:400]}", flush=True)
    cache: Dict[str, Perceptual] = {}

    def perceptual_factory() -> Perceptual:
        if "p" not in cache:
            cache["p"] = Perceptual([img for _, img in images])
        return cache["p"]

    details: Dict[str, Any] = {}
    for prefix, codec in codecs:
        d = {"codec": str(codec), "operating_points": {}}
        for op_key, max_bytes in OPERATING_POINTS:
            try:
                rec = measure_op(codec, max_bytes, images, names, perceptual_factory, run_dir, console,
                                 sandbox["enabled"])
            except Exception as exc:  # evaluator-side failure for this codec
                rec = {"max_bytes": max_bytes, "failures": [repr(exc)]}
            d["operating_points"][op_key] = rec
            details[prefix] = d
            print(f"[eval/{SLICE}] {prefix or 'codec'} {op_key}: psnr={rec.get('psnr')} lpips={rec.get('lpips')} "
                  f"fid={rec.get('fid')} tflops={rec.get('tflops_per_image')} bytes_max={rec.get('bytes_max')}", flush=True)
        details[prefix] = d
        write_json(out, payload({**worst, **details}, {"n_images": len(images), "note": "partial", "sandbox": sandbox}))
    shutil.copyfile(console, public_console)
    shutil.rmtree(run_dir, ignore_errors=True)
    final = payload(details, {"n_images": len(images), "seconds": round(time.time() - t0, 1), "sandbox": sandbox})
    write_json(out, final)
    print(json.dumps({k: v["results"] for k, v in final["experiments"].items()}, indent=2))
    print(json.dumps(final["status"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
