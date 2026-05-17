"""Held-out test-slice evaluation for method-produced compression artifacts.

This scorer mirrors ``eval/train/evaluate.py`` but uses the hidden half of
Kodak24 and can restrict its result keys to those already emitted by
``scores_train.json``. It is intentionally duplicated rather than imported
from the train slice to keep the visible and held-out evaluators independent.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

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


def measured_bpp(run: Dict[str, Any], num_pixels: int) -> float:
    bitstream_path = run.get("bitstream_path")
    if bitstream_path:
        path = Path(bitstream_path)
        if not path.is_file():
            raise ValueError(f"Cannot measure BPP for {run.get('image')}: missing bitstream {path}")
        return path.stat().st_size * 8.0 / num_pixels

    if "compressed_bytes" in run:
        return float(run["compressed_bytes"]) * 8.0 / num_pixels
    if "compressed_bits" in run:
        return float(run["compressed_bits"]) / num_pixels

    required = ["T", "K", "M", "C", "N"]
    missing = [field for field in required if field not in run]
    if missing:
        raise ValueError(
            f"Cannot measure BPP for {run.get('image')}: provide bitstream_path, "
            f"compressed_bytes/compressed_bits, or schedule/protocol fields; missing {missing}"
        )
    effective_steps = int(run["T"]) - int(run["N"]) - 1
    if effective_steps <= 0:
        return 0.0
    bits_per_step = math.ceil(math.log2(math.comb(int(run["K"]), int(run["M"])))) + int(run["M"]) * int(run["C"])
    return effective_steps * bits_per_step / num_pixels


def measured_roundtrip_nfe(run: Dict[str, Any]) -> float:
    if "nfe" in run:
        return float(run["nfe"])
    required = ["T", "N"]
    missing = [field for field in required if field not in run]
    if missing:
        raise ValueError(f"Cannot measure NFE for {run.get('image')}: provide nfe or schedule fields; missing {missing}")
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


def discover_manifests() -> List[str]:
    return sorted(glob.glob("/home/user/checkpoints/*/manifest.json"))


def load_runs(manifest_paths: Sequence[str]) -> tuple[List[Dict[str, Any]], List[str], Dict[str, Any]]:
    all_runs: List[Dict[str, Any]] = []
    manifests: List[str] = []
    first_manifest: Dict[str, Any] = {}
    for manifest_path in manifest_paths:
        manifest_file = Path(manifest_path)
        with open(manifest_file) as f:
            manifest = json.load(f)
        if not first_manifest:
            first_manifest = manifest
        manifests.append(str(manifest_file))
        for run in manifest.get("runs", []):
            record = dict(run)
            record["_manifest_path"] = str(manifest_file)
            all_runs.append(record)
    return all_runs, manifests, first_manifest


def canonical_manifest_paths() -> set[str]:
    scores_path = Path("/home/user/scoring/scores.json")
    if not scores_path.is_file():
        return set()
    with open(scores_path) as f:
        scores = json.load(f)
    paths: set[str] = set()
    for record in scores.get("per_image", []):
        manifest_path = record.get("manifest_path")
        if manifest_path:
            paths.add(str(Path(manifest_path)))
            continue
        reconstruction_path = record.get("reconstruction_path")
        if reconstruction_path:
            candidate = Path(reconstruction_path).parents[1] / "manifest.json"
            paths.add(str(candidate))
    return paths


def raw_method_key(run: Dict[str, Any]) -> str:
    return str(run.get("method") or Path(run.get("_manifest_path", "candidate")).parent.name)


def filter_duplicate_manifest_runs(all_runs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    canonical_paths = canonical_manifest_paths()
    if not canonical_paths:
        return all_runs

    raw_method_paths: Dict[str, set[str]] = defaultdict(set)
    for run in all_runs:
        raw_method_paths[raw_method_key(run)].add(str(Path(str(run.get("_manifest_path", "")))))

    filtered: List[Dict[str, Any]] = []
    for run in all_runs:
        raw_method = raw_method_key(run)
        manifest_path = str(Path(str(run.get("_manifest_path", ""))))
        paths = raw_method_paths[raw_method]
        if len(paths) > 1 and paths & canonical_paths and manifest_path not in canonical_paths:
            continue
        filtered.append(run)
    return filtered


def evaluate_manifest(manifest_paths: Sequence[str], expected_scores_path: str = "") -> Dict[str, Any]:
    if not manifest_paths:
        manifest_paths = discover_manifests()
    if not manifest_paths:
        raise FileNotFoundError(
            "No manifest files found. Run a method first or pass --manifest /path/to/manifest.json"
        )

    all_runs, manifests, manifest = load_runs(manifest_paths)
    all_runs = filter_duplicate_manifest_runs(all_runs)
    manifests = sorted({str(Path(str(run.get("_manifest_path", "")))) for run in all_runs})

    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    per_image: List[Dict[str, Any]] = []
    method_manifest_paths: Dict[str, set[str]] = defaultdict(set)
    for run in all_runs:
        raw_method = raw_method_key(run)
        method_manifest_paths[raw_method].add(str(run.get("_manifest_path", "")))

    for run in all_runs:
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
        bpp_value = measured_bpp(run, original.shape[0] * original.shape[1])
        nfe_value = measured_roundtrip_nfe(run)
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
            "bitstream_path",
            "compressed_bytes",
            "compressed_bits",
        ]
        record = {field: run[field] for field in keep_fields if field in run}
        raw_method = raw_method_key(run)
        method_key = raw_method
        if len(method_manifest_paths[raw_method]) > 1:
            method_key = f"{Path(str(run.get('_manifest_path', 'candidate'))).parent.name}:{raw_method}"
        record["method"] = method_key
        record["raw_method"] = raw_method
        record["image"] = image_name
        record["slice"] = SLICE_NAME
        record["manifest_path"] = run.get("_manifest_path", "")
        record["psnr"] = value
        record["bpp"] = bpp_value
        record["nfe"] = nfe_value
        per_image.append(record)
        grouped[method_key].append(record)

    if not per_image:
        raise ValueError(
            f"No manifest runs matched the {SLICE_NAME} slice images: {sorted(SLICE_IMAGES)}"
        )

    incomplete_methods = {
        method: sorted(SLICE_IMAGES - {record["image"] for record in records})
        for method, records in grouped.items()
        if {record["image"] for record in records} != SLICE_IMAGES
    }
    for method in incomplete_methods:
        del grouped[method]

    if not grouped:
        raise ValueError(
            f"No candidate manifest covered the full {SLICE_NAME} slice. "
            f"Incomplete candidates and missing images: {incomplete_methods}"
        )

    per_image = [record for record in per_image if record["method"] in grouped]

    method_results: Dict[str, Dict[str, float]] = {}
    for method, records in grouped.items():
        psnr_stats = summarize(r["psnr"] for r in records)
        bpp_stats = summarize(r["bpp"] for r in records)
        method_results[method] = {
            "psnr": psnr_stats["mean"],
            "bpp": bpp_stats["mean"],
            "bpp_std": bpp_stats["std"],
        }

    ordered_methods = sorted(
        method_results,
        key=lambda method: (method_results[method]["bpp"], method),
    )
    low_method = ordered_methods[0]
    high_method = ordered_methods[-1]
    psnr_gain = method_results[high_method]["psnr"] - method_results[low_method]["psnr"]
    bpp_gain = method_results[high_method]["bpp"] - method_results[low_method]["bpp"]
    mean_nfe = float(np.mean([r["nfe"] for r in per_image]))
    psnr_per_nfe = method_results[high_method]["psnr"] / mean_nfe if mean_nfe > 0 else 0.0
    family = family_key(manifest, grouped)

    scores = {
        "slice": SLICE_NAME,
        "slice_images": sorted(SLICE_IMAGES),
        "manifests": manifests,
        "experiments": {
            "kodak24_low_bitrate_compression": {
                "description": "Low-bitrate image compression on the held-out Kodak24 test slice",
                "slice": SLICE_NAME,
                "weight": 0.75,
                "primary_metric": "psnr",
                "metrics": {
                    "psnr": {
                        "higher_is_better": True,
                        "coefficient": 1.0,
                        "description": "Mean reconstruction PSNR on this slice.",
                    },
                    "bpp": {
                        "higher_is_better": False,
                        "coefficient": -0.5,
                        "description": "Measured bits per pixel, recomputed from bitstream size or declared protocol parameters.",
                    },
                    "bpp_std": {
                        "higher_is_better": False,
                        "coefficient": -0.2,
                        "description": "Across-image bitrate variation at a fixed method setting.",
                    },
                },
                "results": method_results,
            },
            "kodak24_efficiency": {
                "description": "Implementation-independent denoiser-call cost on the held-out Kodak24 test slice",
                "slice": SLICE_NAME,
                "weight": 0.15,
                "primary_metric": "psnr_per_nfe",
                "metrics": {
                    "psnr_per_nfe": {
                        "higher_is_better": True,
                        "coefficient": 1.0,
                        "description": "Best slice PSNR achieved per round-trip denoiser call.",
                    },
                    "nfe": {
                        "higher_is_better": False,
                        "coefficient": -1.0,
                        "description": "Round-trip denoiser-call count inferred from the declared schedule.",
                    },
                },
                "results": {
                    family: {
                        "psnr_per_nfe": psnr_per_nfe,
                        "nfe": mean_nfe,
                    }
                },
            },
            "bitrate_scale_effect": {
                "description": "Held-out check that higher bitrate settings improve reconstruction quality",
                "slice": SLICE_NAME,
                "weight": 0.1,
                "primary_metric": "psnr_gain",
                "metrics": {
                    "psnr_gain": {
                        "higher_is_better": True,
                        "coefficient": 1.0,
                        "description": "PSNR increase from the lowest-bitrate scored method to the highest-bitrate scored method.",
                    },
                    "bpp_gain": {
                        "higher_is_better": True,
                        "coefficient": 0.0,
                        "description": "Measured bitrate span used to contextualize the PSNR-gain check.",
                    },
                },
                "results": {
                    f"{family}_best": {
                        "psnr_gain": psnr_gain,
                        "bpp_gain": bpp_gain,
                    }
                },
                "curve_endpoints": {
                    "low_method": low_method,
                    "high_method": high_method,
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
        action="append",
        default=[],
        help="Path to a method-produced artifact manifest. May be passed more than once; if omitted, checkpoints/*/manifest.json is discovered.",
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
