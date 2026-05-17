"""Held-out test-slice evaluation for method-produced Turbo-DDCM artifacts.

This scorer mirrors ``eval/train/evaluate.py`` but uses the hidden half of
Kodak24 and can restrict its result keys to those already emitted by
``scores_train.json``. It is intentionally duplicated rather than imported
from the train slice to keep the visible and held-out evaluators independent.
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


SLICE_NAME = "test"
SLICE_IMAGES = {
    "kodim02",
    "kodim04",
    "kodim06",
    "kodim08",
    "kodim10",
    "kodim12",
    "kodim14",
    "kodim16",
    "kodim18",
    "kodim20",
    "kodim22",
    "kodim24",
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


def load_expected_result_keys(path: str) -> Dict[str, set[str]]:
    score_path = Path(path)
    if not score_path.is_file():
        return {}
    with open(score_path) as f:
        scores = json.load(f)
    experiments = scores.get("experiments", scores)
    expected: Dict[str, set[str]] = {}
    for exp_name, exp_data in experiments.items():
        if not isinstance(exp_data, dict):
            continue
        results = exp_data.get("results", exp_data)
        if not isinstance(results, dict):
            continue
        keys = {key for key in results if not str(key).startswith("_")}
        if keys:
            expected[exp_name] = keys
    return expected


def enforce_expected_result_keys(scores: Dict[str, Any], expected: Dict[str, set[str]]) -> None:
    if not expected:
        return
    for exp_name, expected_keys in expected.items():
        if exp_name not in scores["experiments"]:
            raise ValueError(f"Train scores included experiment {exp_name}, but test scores did not")
        results = scores["experiments"][exp_name]["results"]
        actual_keys = {key for key in results if not str(key).startswith("_")}
        missing = expected_keys - actual_keys
        if missing:
            raise ValueError(
                f"Test slice missing result key(s) from train scores for {exp_name}: {sorted(missing)}"
            )
        scores["experiments"][exp_name]["results"] = {
            key: results[key] for key in sorted(expected_keys)
        }
    scores["expected_result_keys_from_train"] = {
        exp_name: sorted(keys) for exp_name, keys in sorted(expected.items())
    }


def evaluate_manifest(manifest_path: str, expected_scores_path: str = "") -> Dict[str, Any]:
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
                "description": "Turbo-DDCM on the held-out Kodak24 test slice",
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
                "description": "Implementation-independent denoiser-call cost on the held-out Kodak24 test slice",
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
                "description": "Held-out check that higher bitrate settings improve reconstruction quality",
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
    enforce_expected_result_keys(scores, load_expected_result_keys(expected_scores_path))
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
        default="/home/user/scoring/scores_test.json",
        help="Path to write scoring/scores_test.json.",
    )
    parser.add_argument(
        "--expected-scores",
        default="/home/user/scoring/scores_train.json",
        help="Optional train scores file whose method/result keys the test slice must match.",
    )
    args = parser.parse_args()

    scores = evaluate_manifest(args.manifest, args.expected_scores)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        json.dump(scores, f, indent=2, allow_nan=False)
    print(json.dumps(scores["experiments"], indent=2))


if __name__ == "__main__":
    main()
