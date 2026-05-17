"""Train-slice evaluation for method-produced Turbo-DDCM artifacts.

This scorer reads the same manifest contract as ``scripts/evaluate.sh`` and
scores only the visible half of Kodak24. It does not import from ``method/`` or
from ``eval/test/`` so future methods can replace the compressor while keeping
the artifact interface stable.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
from PIL import Image


SLICE_NAME = "train"
SLICE_IMAGES = {
    "kodim01",
    "kodim03",
    "kodim05",
    "kodim07",
    "kodim09",
    "kodim11",
    "kodim13",
    "kodim15",
    "kodim17",
    "kodim19",
    "kodim21",
    "kodim23",
}


def load_rgb(path: str, size: tuple[int, int] | None = None) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    if size is not None and image.size != size:
        image = image.resize(size, Image.BICUBIC)
    return np.asarray(image, dtype=np.float32) / 255.0


def psnr(original: np.ndarray, reconstruction: np.ndarray) -> float:
    mse = float(np.mean((original - reconstruction) ** 2))
    if mse <= 1e-12:
        return float("inf")
    return 20.0 * math.log10(1.0 / math.sqrt(mse))


def turbo_ddcm_bpp(run: Dict[str, Any], num_pixels: int) -> float:
    required = ["T", "K", "M", "C", "N"]
    missing = [field for field in required if field not in run]
    if missing:
        raise ValueError(f"Cannot recompute BPP for {run.get('image')}: missing {missing}")
    effective_steps = int(run["T"]) - int(run["N"]) - 1
    if effective_steps <= 0:
        return 0.0
    bits_per_step = math.ceil(math.log2(math.comb(int(run["K"]), int(run["M"])))) + int(run["M"]) * int(run["C"])
    return effective_steps * bits_per_step / num_pixels


def turbo_ddcm_roundtrip_nfe(run: Dict[str, Any]) -> int:
    required = ["T", "N"]
    missing = [field for field in required if field not in run]
    if missing:
        raise ValueError(f"Cannot recompute NFE for {run.get('image')}: missing {missing}")
    return max(0, int(run["T"]) - int(run["N"]) - 1) + int(run["T"])


def summarize(values: Iterable[float]) -> Dict[str, float]:
    arr = np.asarray(list(values), dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
    }


def run_image_id(run: Dict[str, Any]) -> str:
    if run.get("image"):
        return str(run["image"])
    original_path = run.get("original_path")
    if original_path:
        return Path(original_path).stem
    reconstruction_path = run.get("reconstruction_path")
    if reconstruction_path:
        return Path(reconstruction_path).stem.split("_")[0]
    raise ValueError("Manifest run lacks image, original_path, and reconstruction_path")


def family_key(manifest: Dict[str, Any], grouped_methods: Dict[str, List[Dict[str, Any]]]) -> str:
    experiment = str(manifest.get("experiment", ""))
    if experiment.startswith("kodak24_") and len(experiment) > len("kodak24_"):
        return experiment[len("kodak24_") :]
    methods = sorted(grouped_methods)
    if methods:
        common = methods[0]
        for method in methods[1:]:
            limit = min(len(common), len(method))
            idx = 0
            while idx < limit and common[idx] == method[idx]:
                idx += 1
            common = common[:idx]
        return common.rstrip("_-") or methods[0]
    return "candidate"


def evaluate_manifest(manifest_path: str) -> Dict[str, Any]:
    manifest_file = Path(manifest_path)
    with open(manifest_file) as f:
        manifest = json.load(f)

    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    per_image: List[Dict[str, Any]] = []

    for run in manifest["runs"]:
        image_name = run_image_id(run)
        if image_name not in SLICE_IMAGES:
            continue

        reconstruction = load_rgb(run["reconstruction_path"])
        width_height = (reconstruction.shape[1], reconstruction.shape[0])
        original = load_rgb(run["original_path"], width_height)
        if original.shape != reconstruction.shape:
            raise ValueError(
                f"Shape mismatch for {run_image_id(run)}: "
                f"{original.shape} vs {reconstruction.shape}"
            )

        value = psnr(original, reconstruction)
        bpp_value = turbo_ddcm_bpp(run, original.shape[0] * original.shape[1])
        nfe_value = turbo_ddcm_roundtrip_nfe(run)
        keep_fields = [
            "method",
            "image",
            "M",
            "T",
            "K",
            "C",
            "N",
            "bpp",
            "runtime",
            "nfe",
            "original_path",
            "reconstruction_path",
        ]
        record = {field: run[field] for field in keep_fields if field in run}
        record["image"] = image_name
        record["slice"] = SLICE_NAME
        record["psnr"] = value
        record["bpp"] = bpp_value
        record["nfe"] = nfe_value
        per_image.append(record)
        grouped[run["method"]].append(record)

    if not per_image:
        raise ValueError(
            f"No manifest runs matched the {SLICE_NAME} slice images: {sorted(SLICE_IMAGES)}"
        )

    method_results: Dict[str, Dict[str, float]] = {}
    for method, records in grouped.items():
        psnr_stats = summarize(r["psnr"] for r in records)
        bpp_stats = summarize(r["bpp"] for r in records)
        method_results[method] = {
            "psnr": psnr_stats["mean"],
            "bpp": bpp_stats["mean"],
        }

    best_psnr = max((v["psnr"] for v in method_results.values()), default=float("nan"))
    mean_nfe = float(np.mean([r["nfe"] for r in per_image]))
    family = family_key(manifest, grouped)

    scores = {
        "slice": SLICE_NAME,
        "slice_images": sorted(SLICE_IMAGES),
        "manifest": str(manifest_file),
        "experiments": {
            "kodak24_turbo_ddcm": {
                "description": "Turbo-DDCM on the visible Kodak24 train slice",
                "slice": SLICE_NAME,
                "weight": 0.75,
                "primary_metric": "psnr",
                "metrics": {
                    "psnr": {"higher_is_better": True, "coefficient": 1.0},
                    "bpp": {"higher_is_better": False, "coefficient": -0.5},
                },
                "results": method_results,
            },
            "kodak24_efficiency": {
                "description": "Implementation-independent denoiser-call cost on the visible Kodak24 train slice",
                "slice": SLICE_NAME,
                "weight": 0.15,
                "primary_metric": "nfe",
                "metrics": {
                    "nfe": {"higher_is_better": False, "coefficient": -1.0},
                },
                "results": {
                    family: {
                        "nfe": mean_nfe,
                    }
                },
            },
            "more_atoms_effect": {
                "description": "Visible-slice check that higher bitrate settings improve reconstruction quality",
                "slice": SLICE_NAME,
                "weight": 0.1,
                "primary_metric": "psnr",
                "metrics": {
                    "psnr": {"higher_is_better": True, "coefficient": 1.0},
                },
                "results": {
                    f"{family}_best": {
                        "psnr": best_psnr,
                    }
                },
            },
        },
        "per_image": per_image,
    }
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        default="/home/user/checkpoints/turbo_ddcm/manifest.json",
        help="Path to a method-produced artifact manifest.",
    )
    parser.add_argument(
        "--output",
        default="/home/user/scoring/scores_train.json",
        help="Path to write scoring/scores_train.json.",
    )
    args = parser.parse_args()

    scores = evaluate_manifest(args.manifest)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        json.dump(scores, f, indent=2, allow_nan=False)
    print(json.dumps(scores["experiments"], indent=2))


if __name__ == "__main__":
    main()
