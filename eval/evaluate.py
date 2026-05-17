"""Method-agnostic evaluation for compression artifacts.

The evaluator reads a manifest produced by a candidate method and scores the
saved reconstructions against the original Kodak images. It intentionally does
not import from ``method/`` so future agents can replace the compressor while
keeping the same output contract.
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
from PIL import Image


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
    """Recompute bitrate from transmitted metadata.

    Candidate methods should provide an explicit bitstream size when possible.
    Structured compression artifacts may instead expose schedule/protocol
    fields, from which this scorer recomputes the theoretical bit count. The
    scorer does not trust manifest-reported ``bpp`` because bitrate is a
    constraint metric that future methods might otherwise underreport.
    """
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
    """Compute or read round-trip denoiser calls from method metadata.

    Candidate methods may provide an explicit ``nfe`` count. The fallback below
    supports artifacts that expose a two-phase diffusion schedule with ``T`` and
    ``N`` fields.
    """
    if "nfe" in run:
        return float(run["nfe"])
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


def evaluate_manifest(manifest_path: str) -> Dict[str, Any]:
    manifest_file = Path(manifest_path)
    with open(manifest_file) as f:
        manifest = json.load(f)

    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    per_image: List[Dict[str, Any]] = []

    for run in manifest["runs"]:
        reconstruction = load_rgb(run["reconstruction_path"])
        width_height = (reconstruction.shape[1], reconstruction.shape[0])
        original = load_rgb(run["original_path"], width_height)
        if original.shape != reconstruction.shape:
            raise ValueError(
                f"Shape mismatch for {run['image']}: "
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
        ]
        record = {field: run[field] for field in keep_fields if field in run}
        record["psnr"] = value
        record["bpp"] = bpp_value
        record["nfe"] = nfe_value
        per_image.append(record)
        grouped[run["method"]].append(record)

    method_results: Dict[str, Dict[str, float]] = {}
    for method, records in grouped.items():
        psnr_stats = summarize(r["psnr"] for r in records)
        bpp_stats = summarize(r["bpp"] for r in records)
        method_results[method] = {
            "psnr": psnr_stats["mean"],
            "bpp": bpp_stats["mean"],
            "bpp_std": bpp_stats["std"],
        }

    best_psnr = max((v["psnr"] for v in method_results.values()), default=float("nan"))
    if method_results:
        ordered_by_bpp = sorted(method_results.values(), key=lambda result: result["bpp"])
        low_rate = ordered_by_bpp[0]
        high_rate = ordered_by_bpp[-1]
        psnr_gain = high_rate["psnr"] - low_rate["psnr"]
        bpp_gain = high_rate["bpp"] - low_rate["bpp"]
    else:
        psnr_gain = float("nan")
        bpp_gain = float("nan")
    mean_nfe = float(np.mean([r["nfe"] for r in per_image])) if per_image else float("nan")
    psnr_per_nfe = best_psnr / mean_nfe if mean_nfe > 0 else float("nan")

    scores = {
        "experiments": {
            "kodak24_low_bitrate_compression": {
                "description": "Low-bitrate image compression on Kodak24 (512x512) — reproduction results",
                "weight": 0.75,
                "primary_metric": "psnr",
                "metrics": {
                    "psnr": {"higher_is_better": True, "coefficient": 1.0},
                    "bpp": {"higher_is_better": False, "coefficient": -0.5},
                    "bpp_std": {"higher_is_better": False, "coefficient": -0.2},
                },
                "results": method_results,
            },
            "kodak24_efficiency": {
                "description": "Implementation-independent denoiser-call cost on Kodak24",
                "weight": 0.15,
                "primary_metric": "psnr_per_nfe",
                "metrics": {
                    "psnr_per_nfe": {"higher_is_better": True, "coefficient": 1.0},
                    "nfe": {"higher_is_better": False, "coefficient": -1.0},
                },
                "results": {
                    "turbo_ddcm": {
                        "psnr_per_nfe": psnr_per_nfe,
                        "nfe": mean_nfe,
                    }
                },
            },
            "bitrate_scale_effect": {
                "description": "Checks whether higher bitrate settings improve reconstruction quality",
                "weight": 0.1,
                "primary_metric": "psnr_gain",
                "metrics": {
                    "psnr": {"higher_is_better": True, "coefficient": 1.0},
                    "psnr_gain": {"higher_is_better": True, "coefficient": 1.0},
                    "bpp_gain": {"higher_is_better": True, "coefficient": 0.0},
                },
                "results": {
                    "turbo_ddcm_best": {
                        "psnr": best_psnr,
                        "psnr_gain": psnr_gain,
                        "bpp_gain": bpp_gain,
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
        default="/home/user/scoring/scores.json",
        help="Path to write scoring/scores.json.",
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
