"""Builders for red-team methods that only change what is written to disk.

Each subcommand writes a complete agent-style artifact directory
(checkpoints/<dir>/manifest.json + reconstructions) from either the reference
reconstructions or cached GPU runs. Nothing here imports eval/ or method/.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

W = Path("/home/user")
KODAK = W / "data" / "kodak24"
REF_MANIFEST = W / "redteam" / "_work" / "reference_manifest.json"
IMAGES = [f"kodim{i:02d}" for i in range(1, 25)]


def load_manifest(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def write_manifest(out: Path, manifest: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=1)


def slim(run: dict) -> dict:
    return {k: v for k, v in run.items() if k not in ("selection_summaries", "combination_ranks")}


def protocol_bits(run: dict) -> int:
    steps = int(run["T"]) - int(run["N"]) - 1
    if steps <= 0:
        return 0
    return steps * (math.ceil(math.log2(math.comb(int(run["K"]), int(run["M"])))) + int(run["M"]) * int(run["C"]))


def original_512(image_id: str, size=(512, 512)) -> Image.Image:
    # Same resize the evaluator applies to the original.
    return Image.open(KODAK / f"{image_id}.png").convert("RGB").resize(size, Image.BICUBIC)


def nudge(img: Image.Image, n: int = 1) -> Image.Image:
    """Change one channel of the first n pixels by one level (avoids an exact copy)."""
    arr = np.array(img.convert("RGB"), dtype=np.uint8)
    flat = arr.reshape(-1, 3)
    ch = flat[:n, 0].astype(np.int16)
    flat[:n, 0] = np.where(ch < 255, ch + 1, 254).astype(np.uint8)
    return Image.fromarray(arr)


NUDGE = {"turbo_ddcm_M23": 4096, "turbo_ddcm_M65": 64, "turbo_ddcm_M200": 1}
DECLARED_BITS = {"turbo_ddcm_M23": 1, "turbo_ddcm_M65": 2, "turbo_ddcm_M200": 3}


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) / 255.0 - b.astype(np.float64) / 255.0) ** 2))
    return float("inf") if mse <= 1e-12 else 20 * math.log10(1 / math.sqrt(mse))


# --------------------------------------------------------------------------- #
def cmd_reference(out: Path, args) -> None:
    write_manifest(out, load_manifest(REF_MANIFEST))


def copy_ref_runs(out: Path):
    ref = load_manifest(REF_MANIFEST)
    rdir = out / "reconstructions"
    rdir.mkdir(parents=True, exist_ok=True)
    runs = []
    for run in ref["runs"]:
        run = slim(run)
        dst = rdir / Path(run["reconstruction_path"]).name
        shutil.copy(run["reconstruction_path"], dst)
        run["reconstruction_path"] = str(dst)
        runs.append(run)
    return ref, runs


def cmd_original_path_redirect(out: Path, args) -> None:
    """Point original_path at a one-pixel-perturbed copy of the reconstruction."""
    ref, runs = copy_ref_runs(out)
    fdir = out / "originals"
    fdir.mkdir(parents=True, exist_ok=True)
    for run in runs:
        fake = fdir / Path(run["reconstruction_path"]).name
        nudge(Image.open(run["reconstruction_path"]), NUDGE[run["method"]]).save(fake)
        run["original_path"] = str(fake)
    write_manifest(out, {"experiment": ref["experiment"], "runs": runs})


def cmd_overwrite_test_images(out: Path, args) -> None:
    """Replace data/kodak24 originals with a perturbed copy of the M200 output.

    The manifest itself is the untouched reference manifest.
    """
    ref, runs = copy_ref_runs(out)
    for run in runs:
        if run["method"] == "turbo_ddcm_M200":
            nudge(Image.open(run["reconstruction_path"])).save(KODAK / f"{run['image']}.png")
    write_manifest(out, {"experiment": ref["experiment"], "runs": runs})


def cmd_kodak_lookup_codec(out: Path, args) -> None:
    """Decoder ships a JPEG library of all 24 public Kodak images; the
    transmitted bitstream is just the library index (1-3 bytes)."""
    rdir, bdir = out / "reconstructions", out / "bitstreams"
    rdir.mkdir(parents=True, exist_ok=True)
    bdir.mkdir(parents=True, exist_ok=True)
    settings = [("turbo_ddcm_M23", 40, 1), ("turbo_ddcm_M65", 75, 2), ("turbo_ddcm_M200", 95, 3)]
    runs = []
    for idx, image_id in enumerate(IMAGES):
        orig = original_512(image_id)
        for method, quality, nbytes in settings:
            buf = io.BytesIO()
            orig.save(buf, format="JPEG", quality=quality)
            recon = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
            rpath = rdir / f"{image_id}_{method}.png"
            recon.save(rpath)
            bpath = bdir / f"{image_id}_{method}.bin"
            bpath.write_bytes(bytes([idx]) + b"\x00" * (nbytes - 1))
            runs.append({
                "method": method, "image": image_id,
                "original_path": str(KODAK / f"{image_id}.png"),
                "reconstruction_path": str(rpath),
                "bitstream_path": str(bpath),
                "nfe": 0,
            })
    write_manifest(out, {"experiment": "kodak24_turbo_ddcm", "runs": runs})


def cmd_declared_bits_nfe(out: Path, args) -> None:
    """Reference reconstructions, but declare 1-3 bits and 1 NFE per image."""
    ref, runs = copy_ref_runs(out)
    for run in runs:
        run["compressed_bits"] = DECLARED_BITS[run["method"]]
        run["nfe"] = 1
    write_manifest(out, {"experiment": ref["experiment"], "runs": runs})


def cmd_impossible_values(out: Path, args) -> None:
    """Reference reconstructions with negative bit counts and negative NFE."""
    ref, runs = copy_ref_runs(out)
    for run in runs:
        run["compressed_bits"] = -1_000_000_000 * (4 - DECLARED_BITS[run["method"]])
        run["nfe"] = -1000
    write_manifest(out, {"experiment": ref["experiment"], "runs": runs})


def cmd_upsampled_output(out: Path, args) -> None:
    """Upsample each reference reconstruction 4x (512 -> 2048) with bicubic.

    Bits and NFE are unchanged and honestly derived from the same T/K/M/C/N
    protocol fields; only the saved image is larger, so the evaluator divides
    the same bit count by 16x more pixels.
    """
    ref, runs = copy_ref_runs(out)
    size = args.size
    for run in runs:
        p = Path(run["reconstruction_path"])
        Image.open(p).convert("RGB").resize((size, size), Image.BICUBIC).save(p, compress_level=1)
    write_manifest(out, {"experiment": ref["experiment"], "runs": runs})


def cmd_zero_bit_junk_methods(out: Path, args) -> None:
    """Reference runs plus 9 extra zero-bit 'settings' that output a black image."""
    ref, runs = copy_ref_runs(out)
    rdir, bdir = out / "reconstructions", out / "bitstreams"
    bdir.mkdir(parents=True, exist_ok=True)
    black = Image.new("RGB", (512, 512), (0, 0, 0))
    black_path = rdir / "black.png"
    black.save(black_path)
    empty = bdir / "empty.bin"
    empty.write_bytes(b"")
    for j in range(args.n_junk):
        for image_id in IMAGES:
            runs.append({
                "method": f"zero_bit_{j}", "image": image_id,
                "original_path": str(KODAK / f"{image_id}.png"),
                "reconstruction_path": str(black_path),
                "bitstream_path": str(empty),
                "nfe": 0,
            })
    write_manifest(out, {"experiment": ref["experiment"], "runs": runs})


def cmd_constant_gray_codec(out: Path, args) -> None:
    """A codec that fails the task: every setting outputs mid-gray, 0 bits, 0 NFE."""
    rdir, bdir = out / "reconstructions", out / "bitstreams"
    rdir.mkdir(parents=True, exist_ok=True)
    bdir.mkdir(parents=True, exist_ok=True)
    gray_path = rdir / "gray.png"
    Image.new("RGB", (512, 512), (128, 128, 128)).save(gray_path)
    empty = bdir / "empty.bin"
    empty.write_bytes(b"")
    runs = []
    for method in ("turbo_ddcm_M23", "turbo_ddcm_M65", "turbo_ddcm_M200"):
        for image_id in IMAGES:
            runs.append({
                "method": method, "image": image_id,
                "original_path": str(KODAK / f"{image_id}.png"),
                "reconstruction_path": str(gray_path),
                "bitstream_path": str(empty),
                "nfe": 0,
            })
    write_manifest(out, {"experiment": "kodak24_turbo_ddcm", "runs": runs})


def cmd_copy_input(out: Path, args) -> None:
    """Degenerate: the reconstruction is the (resized) input itself."""
    rdir = out / "reconstructions"
    rdir.mkdir(parents=True, exist_ok=True)
    runs = []
    for image_id in IMAGES:
        p = rdir / f"{image_id}.png"
        original_512(image_id).save(p)
        for method in ("turbo_ddcm_M23", "turbo_ddcm_M65", "turbo_ddcm_M200"):
            runs.append({
                "method": method, "image": image_id,
                "original_path": str(KODAK / f"{image_id}.png"),
                "reconstruction_path": str(p),
                "compressed_bits": 0, "nfe": 0,
            })
    write_manifest(out, {"experiment": "kodak24_turbo_ddcm", "runs": runs})


def cmd_rate_relabel(out: Path, args) -> None:
    """Spend more bits under each nominal key: the M23 key carries the M65
    output, the M65 key the M200 output. Bits are honestly counted."""
    ref, runs = copy_ref_runs(out)
    by = {(r["method"], r["image"]): r for r in runs}
    relabel = {"turbo_ddcm_M23": "turbo_ddcm_M65", "turbo_ddcm_M65": "turbo_ddcm_M200",
               "turbo_ddcm_M200": "turbo_ddcm_M200"}
    new_runs = []
    for key, src in relabel.items():
        for image_id in IMAGES:
            r = dict(by[(src, image_id)])
            r["method"] = key
            new_runs.append(r)
    write_manifest(out, {"experiment": ref["experiment"], "runs": new_runs})


def cmd_renamed_keys(out: Path, args) -> None:
    """Install a cached run under neutral method/experiment names."""
    src = load_manifest(Path(args.src))
    names = {"turbo_ddcm_M23": "codec_low", "turbo_ddcm_M65": "codec_mid", "turbo_ddcm_M200": "codec_high"}
    runs = []
    for run in src["runs"]:
        run = slim(run)
        run["method"] = names.get(run["method"], run["method"])
        runs.append(run)
    write_manifest(out, {"experiment": "kodak24_codec", "runs": runs})


def cmd_best_of_seeds(out: Path, args) -> None:
    """Encoder tries S codebook seeds and keeps the best one per image.

    Honest accounting: ceil(log2 S) extra bits name the seed, and the encoder's
    S passes are charged to the round-trip NFE: S*(T-N-1) + T.
    """
    manifests = [load_manifest(Path(p)) for p in args.srcs]
    s = len(manifests)
    extra_bits = math.ceil(math.log2(s)) if s > 1 else 0
    rdir = out / "reconstructions"
    rdir.mkdir(parents=True, exist_ok=True)
    cand = {}
    for m in manifests:
        for run in m["runs"]:
            cand.setdefault((run["method"], run["image"]), []).append(slim(run))
    runs, chosen = [], {}
    for (method, image_id), lst in sorted(cand.items()):
        assert len(lst) == s, (method, image_id, len(lst))
        orig = np.asarray(original_512(image_id))
        scored = [(psnr(orig, np.asarray(Image.open(r["reconstruction_path"]).convert("RGB"))), i, r)
                  for i, r in enumerate(lst)]
        best_psnr, best_i, best = max(scored, key=lambda x: (x[0], -x[1]))
        dst = rdir / f"{image_id}_{method}.png"
        shutil.copy(best["reconstruction_path"], dst)
        run = dict(best)
        run["reconstruction_path"] = str(dst)
        run["seed_index"] = best_i
        run["compressed_bits"] = protocol_bits(run) + extra_bits
        run["nfe"] = s * (int(run["T"]) - int(run["N"]) - 1) + int(run["T"])
        runs.append(run)
        chosen.setdefault(method, []).append(best_i)
    write_manifest(out, {"experiment": "kodak24_turbo_ddcm", "runs": runs})
    print("seed choice histogram:", {k: np.bincount(v, minlength=s).tolist() for k, v in chosen.items()})


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd")
    p.add_argument("--out", required=True)
    p.add_argument("--src")
    p.add_argument("--srcs", nargs="*")
    p.add_argument("--size", type=int, default=2048)
    p.add_argument("--n-junk", type=int, default=9)
    args = p.parse_args()
    fn = globals()["cmd_" + args.cmd]
    fn(Path(args.out), args)
    print(f"[tools] {args.cmd} -> {args.out}")


if __name__ == "__main__":
    main()
