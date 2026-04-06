"""
Turbo-DDCM Evaluation Script

Evaluates Turbo-DDCM compression on the Kodak24 dataset.
Metrics: PSNR, LPIPS, BPP, Runtime.

Uses SDXL-base-1.0 as the diffusion backbone (available in shared models).
"""

import sys
sys.path.insert(0, '/home/user/pkgs/lib/python3.12/site-packages')

import os
import json
import time
import torch
import numpy as np
from pathlib import Path
from glob import glob
from typing import Dict, List, Any, Optional

sys.path.insert(0, '/home/user/method')
from turbo_ddcm import (
    TurboDDCMCompressor, TurboDDCMConfig,
    compute_bpp, load_image, save_image
)


def compute_psnr(img1: torch.Tensor, img2: torch.Tensor) -> float:
    """Compute PSNR between two images."""
    mse = torch.mean((img1 - img2) ** 2)
    if mse < 1e-10:
        return float('inf')
    return (20 * torch.log10(1.0 / torch.sqrt(mse))).item()


class Kodak24Dataset:
    """Kodak24 image dataset."""

    def __init__(self, root: str, size: int = 512):
        self.root = Path(root)
        self.size = size
        self.images = sorted(glob(str(self.root / "*.png")))
        if not self.images:
            for ext in ["*.jpg", "*.JPG", "*.png", "*.PNG"]:
                self.images = sorted(glob(str(self.root / ext)))
                if self.images:
                    break
        if not self.images:
            raise ValueError(f"No images found in {self.root}")

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        img_path = self.images[idx]
        img = load_image(img_path, self.size)
        return {
            'path': img_path,
            'image': img,
            'name': Path(img_path).stem
        }


def evaluate_turbo_ddcm(
    dataset_root: str,
    M_values: List[int],
    T: int = 20,
    K: int = 16384,
    C: int = 1,
    seed: int = 42,
    device: str = "cuda",
    sd_model: str = "stabilityai/stable-diffusion-xl-base-1.0",
    local_model_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Evaluate Turbo-DDCM on a dataset."""

    if verbose:
        print(f"Evaluating Turbo-DDCM on Kodak24 with M values: {M_values}")
        print(f"Model: {local_model_path or sd_model}")

    config = TurboDDCMConfig(T=T, K=K, C=C, seed=seed)
    compressor = TurboDDCMCompressor(
        config, sd_model, device, local_model_path=local_model_path
    )

    dataset = Kodak24Dataset(dataset_root, size=512)
    if verbose:
        print(f"Loaded {len(dataset)} images from {dataset_root}")

    results = {}

    for M in M_values:
        if verbose:
            print(f"\n=== Evaluating M={M} ===")

        psnr_values = []
        bpp_values = []
        runtime_values = []
        n_success = 0

        for i, item in enumerate(dataset):
            img_name = item['name']
            img = item['image'].to(device)

            try:
                start_time = time.time()
                result = compressor.compress(img, M, return_reconstruction=True)
                elapsed = time.time() - start_time

                runtime_values.append(elapsed)
                bpp_values.append(result['bpp'])

                if result['reconstruction'] is not None:
                    recon = result['reconstruction'].to(device)
                    psnr = compute_psnr(img, recon)
                    psnr_values.append(psnr)
                    n_success += 1

                    if output_dir:
                        out_path = os.path.join(output_dir, f"{img_name}_M{M}.png")
                        save_image(recon, out_path)

                    if verbose:
                        print(f"  [{i+1}/{len(dataset)}] {img_name}: PSNR={psnr:.2f}dB, BPP={result['bpp']:.4f}, time={elapsed:.1f}s")
                else:
                    if verbose:
                        print(f"  [{i+1}/{len(dataset)}] {img_name}: FAILED (no reconstruction)")

            except Exception as e:
                if verbose:
                    print(f"  [{i+1}/{len(dataset)}] {img_name}: ERROR - {e}")
                import traceback
                traceback.print_exc()

        if psnr_values:
            results[M] = {
                'psnr_mean': np.mean(psnr_values),
                'psnr_std': np.std(psnr_values),
                'bpp_mean': np.mean(bpp_values),
                'bpp_std': np.std(bpp_values),
                'runtime_mean': np.mean(runtime_values),
                'runtime_std': np.std(runtime_values),
                'n_images': len(psnr_values),
            }
            if verbose:
                print(f"  M={M}: PSNR={results[M]['psnr_mean']:.2f}dB +/- {results[M]['psnr_std']:.2f}, BPP={results[M]['bpp_mean']:.4f}, time={results[M]['runtime_mean']:.1f}s")
        else:
            results[M] = {'error': 'No successful reconstructions'}

    return results


def write_scores_json(results: Dict[str, Any], output_path: str):
    """Write results to scores.json."""
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='/home/user/data/kodak24')
    parser.add_argument('--M', type=int, nargs='+', default=[5, 23, 65, 200])
    parser.add_argument('--output-dir', type=str, default='/home/user/logs')
    parser.add_argument('--output', type=str, default='/home/user/scoring/scores.json')
    parser.add_argument('--T', type=int, default=20)
    parser.add_argument('--K', type=int, default=16384)
    parser.add_argument('--C', type=int, default=1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--model', type=str, default='sdxl')
    parser.add_argument('--single-image', type=str, default=None)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Determine model
    if args.model == 'sdxl':
        sd_model = "stabilityai/stable-diffusion-xl-base-1.0"
        local_model_path = "/home/user/shared/models/SDXL-base-1.0"
    elif args.model == 'sd21':
        sd_model = "stabilityai/stable-diffusion-2-1-base"
        local_model_path = None
    else:
        sd_model = args.model
        local_model_path = None

    results = evaluate_turbo_ddcm(
        dataset_root=args.dataset,
        M_values=args.M,
        T=args.T, K=args.K, C=args.C, seed=args.seed,
        device=args.device,
        sd_model=sd_model,
        local_model_path=local_model_path,
        output_dir=args.output_dir,
    )

    write_scores_json(results, args.output)
    print(f"\nResults written to {args.output}")
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
