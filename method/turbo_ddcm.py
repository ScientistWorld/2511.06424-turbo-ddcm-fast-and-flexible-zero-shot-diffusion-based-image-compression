"""
Turbo-DDCM: Fast and Flexible Zero-Shot Diffusion-Based Image Compression

Paper: "TURBO-DDCM: FAST AND FLEXIBLE ZERO-SHOT DIFFUSION-BASED IMAGE COMPRESSION"
Authors: Vaisman et al., 2025

This module implements the Turbo-DDCM compression algorithm:
1. Generate reproducible Gaussian codebooks for each diffusion timestep
2. For each timestep, select top-M atoms via closed-form thresholding
3. Encode indices with efficient bit protocol
4. Reconstruct during decompression
"""

import sys
sys.path.insert(0, '/home/user/pkgs/lib/python3.12/site-packages')

import math
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass
from functools import lru_cache


@dataclass
class TurboDDCMConfig:
    """Turbo-DDCM configuration."""
    T: int = 20           # Number of diffusion steps
    K: int = 16384       # Codebook size per step
    C: int = 1            # Quantization bits (C=1 gives ±1 coefficients)
    N: int = 0            # Number of DDIM steps at end
    seed: int = 42        # Random seed for reproducible codebooks


class GaussianCodebook:
    """
    Generates reproducible Gaussian codebooks for each diffusion timestep.
    Uses a shared seed so both encoder and decoder produce identical codebooks.
    """

    def __init__(self, config: TurboDDCMConfig, latent_dim: int, device: str = "cuda"):
        self.config = config
        self.latent_dim = latent_dim
        self.device = device
        self.codebooks: Dict[int, torch.Tensor] = {}

    def get_codebook(self, timestep: int) -> torch.Tensor:
        """Get or generate the codebook for a given timestep."""
        if timestep not in self.codebooks:
            gen = torch.Generator(device=self.device)
            gen.manual_seed(self.config.seed + timestep)
            codebook = torch.randn(
                self.latent_dim, self.config.K,
                generator=gen, device=self.device, dtype=torch.float32
            )
            codebook = codebook / (torch.norm(codebook, dim=0, keepdim=True) + 1e-10)
            self.codebooks[timestep] = codebook
        return self.codebooks[timestep]


def compute_bpp(T: int, K: int, M: int, C: int, N: int, num_pixels: int) -> float:
    """Compute bits-per-pixel using Turbo-DDCM's efficient bit protocol (Eq. 15)."""
    effective_steps = T - N - 1
    if effective_steps <= 0:
        return 0.0
    log_binom = math.log2(math.comb(K, M))
    bits_per_step = math.ceil(log_binom) + M * C
    return effective_steps * bits_per_step / num_pixels


def compute_bpp_for_config(config: TurboDDCMConfig, M: int, num_pixels: int) -> float:
    return compute_bpp(config.T, config.K, M, config.C, config.N, num_pixels)


def determine_N(BPP_0: float) -> int:
    """Determine number of DDIM steps N based on preliminary BPP."""
    if BPP_0 <= 0: return 0
    elif BPP_0 <= 0.016: return 5
    elif BPP_0 <= 0.025: return 4
    elif BPP_0 <= 0.043: return 3
    elif BPP_0 <= 0.062: return 2
    elif BPP_0 <= 0.086: return 1
    else: return 0


def thresholding_select_topM(
    inner_products: torch.Tensor, M: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Select top-M indices by absolute value and return signed coefficients."""
    K = inner_products.shape[0]
    M = min(M, K)
    _, top_indices = torch.topk(torch.abs(inner_products), M)
    coefficients = torch.sign(inner_products[top_indices])
    coefficients = torch.where(coefficients == 0, torch.ones_like(coefficients), coefficients)
    return top_indices, coefficients


def construct_normalized_noise(
    codebook: torch.Tensor,
    indices: torch.Tensor,
    coefficients: torch.Tensor
) -> torch.Tensor:
    """Construct the combined noise vector z* from selected atoms."""
    s = torch.zeros(codebook.shape[1], device=codebook.device, dtype=codebook.dtype)
    s[indices] = coefficients
    combined = torch.matmul(codebook, s)
    std = torch.std(combined)
    if std < 1e-8:
        std = 1.0
    return combined / std


def canonicalize_selection(
    indices: torch.Tensor, coefficients: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sort selected atoms by index for order-invariant transmission."""
    order = torch.argsort(indices)
    return indices[order], coefficients[order]


def combination_rank(indices: List[int], K: int) -> int:
    """Lexicographic rank of an increasing M-combination from range(K)."""
    rank = 0
    prev = -1
    M = len(indices)
    for pos, idx in enumerate(indices):
        for candidate in range(prev + 1, idx):
            rank += math.comb(K - candidate - 1, M - pos - 1)
        prev = idx
    return rank


class TurboDDCMCompressor:
    """
    Turbo-DDCM compressor and decompressor.
    Zero-shot: uses a pretrained Stable Diffusion model without any training.
    """

    def __init__(
        self,
        config: TurboDDCMConfig,
        sd_model_name: str = "stabilityai/stable-diffusion-2-1-base",
        device: str = "cuda",
        local_model_path: Optional[str] = None
    ):
        self.config = config
        self.sd_model_name = sd_model_name
        self.local_model_path = local_model_path
        self.device = device
        self._vae = None
        self._unet = None
        self._scheduler = None
        self._text_encoder = None
        self._text_encoder_2 = None
        self._tokenizer = None
        self._null_emb = None
        self._null_pooled = None
        self._null_time_ids = None
        self._latent_scale_factor = None

    def _ensure_models_loaded(self):
        """Load SD models lazily on first use."""
        if self._vae is not None:
            return

        from diffusers import DDPMScheduler, AutoencoderKL, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

        # Try local path first, then HuggingFace
        model_to_load = self.local_model_path or self.sd_model_name
        print(f"Loading model from: {model_to_load}")

        device = self.device

        # Load tokenizer
        tokenizer_path = self.local_model_path
        if tokenizer_path and not self.sd_model_name.endswith("-base"):
            # For SDXL, use the local path
            pass

        self._tokenizer = CLIPTokenizer.from_pretrained(model_to_load, subfolder="tokenizer")

        self._text_encoder = CLIPTextModel.from_pretrained(
            model_to_load, subfolder="text_encoder"
        ).to(device)

        # Load second text encoder for SDXL
        self._text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(
            model_to_load, subfolder="text_encoder_2"
        ).to(device)

        self._vae = AutoencoderKL.from_pretrained(
            model_to_load, subfolder="vae"
        ).to(device)

        self._unet = UNet2DConditionModel.from_pretrained(
            model_to_load, subfolder="unet"
        ).to(device)

        self._scheduler = DDPMScheduler.from_pretrained(
            model_to_load, subfolder="scheduler"
        )

        # Diffusers VAEs expose the latent scaling factor used by Stable
        # Diffusion.  Encoding multiplies by this factor and decoding divides
        # by it.  Inverting the SDXL factor makes the residual scale wrong and
        # prevents M from having the expected rate-distortion effect.
        self._latent_scale_factor = float(getattr(self._vae.config, "scaling_factor", 0.18215))

        self._unet.eval()
        self._vae.eval()
        self._text_encoder.eval()
        if self._text_encoder_2 is not None:
            self._text_encoder_2.eval()

        # Precompute null text embedding
        null_tokens = self._tokenizer(
            "", return_tensors="pt",
            padding="max_length", max_length=77, truncation=True
        ).input_ids.to(device)

        self._null_emb = self._text_encoder(null_tokens)[0]

        # For SDXL: need concatenated embeddings from both text encoders
        # SDXL UNet expects encoder_hidden_states of shape (B, 77, 2048) = 768 + 1280
        if self._text_encoder_2 is not None:
            emb2 = self._text_encoder_2(null_tokens).last_hidden_state
            self._null_emb = torch.cat([self._null_emb, emb2], dim=-1)
            self._null_pooled = self._text_encoder_2(null_tokens).text_embeds
            # time_ids = [original_size(2) + crops_coords_top_left(2) + target_size(2)]
            self._null_time_ids = torch.tensor(
                [[512, 512, 0, 0, 512, 512]], device=device, dtype=torch.float32
            )

        print(f"Models loaded. Latent scale factor: {self._latent_scale_factor}")

    def encode_image_to_latent(self, image: torch.Tensor) -> torch.Tensor:
        """Encode RGB image [0, 1] to latent representation."""
        self._ensure_models_loaded()
        image_01 = image.clamp(0, 1)
        image_n1p1 = image_01 * 2.0 - 1.0
        with torch.no_grad():
            latent_dist = self._vae.encode(image_n1p1).latent_dist
            latent = latent_dist.sample() * self._latent_scale_factor
        return latent

    def decode_latent_to_image(self, latent: torch.Tensor) -> torch.Tensor:
        """Decode latent to RGB image."""
        self._ensure_models_loaded()
        latent_unscaled = latent / self._latent_scale_factor
        with torch.no_grad():
            image = self._vae.decode(latent_unscaled).sample
        image = (image / 2.0 + 0.5).clamp(0, 1)
        return image

    def predict_x0_from_latent(self, noisy_latent: torch.Tensor, timestep: int) -> torch.Tensor:
        """Predict x_0 from noisy latent at given timestep."""
        self._ensure_models_loaded()
        t_tensor = torch.tensor([timestep], device=self.device)
        with torch.no_grad():
            if self._null_time_ids is not None:
                # SDXL with additional embeddings
                added_cond_kwargs = {
                    "text_embeds": self._null_pooled,
                    "time_ids": self._null_time_ids,
                }
                model_pred = self._unet(
                    noisy_latent, t_tensor,
                    encoder_hidden_states=self._null_emb,
                    added_cond_kwargs=added_cond_kwargs,
                ).sample
            else:
                model_pred = self._unet(
                    noisy_latent, t_tensor, encoder_hidden_states=self._null_emb
                ).sample
        alpha_prod_t = self._scheduler.alphas_cumprod[timestep].to(self.device)
        x0_pred = (noisy_latent - (1 - alpha_prod_t).sqrt() * model_pred) / alpha_prod_t.sqrt().clamp(min=1e-8)
        return x0_pred

    def diffuse_step(
        self,
        x_t: torch.Tensor,
        x0_pred: torch.Tensor,
        timestep: int,
        z_star: torch.Tensor
    ) -> torch.Tensor:
        """Perform one diffusion reverse step with the combined noise z*."""
        alpha_t = self._scheduler.alphas_cumprod[timestep].to(self.device)
        t_prev = max(0, timestep - 1)
        alpha_t_prev = self._scheduler.alphas_cumprod[t_prev].to(self.device)

        # Epsilon prediction: eps = (x_t - sqrt(alpha_t) * x0) / sqrt(1 - alpha_t)
        eps_pred = (x_t - alpha_t.sqrt() * x0_pred) / (1 - alpha_t).sqrt().clamp(min=1e-8)

        # Compute noise schedule variance term for DDIM (eta=1)
        var_t = (1 - alpha_t) / (1 - alpha_t_prev).clamp(min=1e-8) * (1 - alpha_t_prev)
        sigma_t = var_t.sqrt()

        # DDIM update: x_{t-1} = sqrt(alpha_{t-1}) * x0 + sqrt(1 - alpha_{t-1} - sigma_t^2) * eps + sigma_t * z
        pred_x_prev = alpha_t_prev.sqrt() * x0_pred + (1 - alpha_t_prev - var_t).sqrt().clamp(min=0) * eps_pred
        x_next = pred_x_prev + sigma_t * z_star
        return x_next

    def compress(
        self,
        image: torch.Tensor,
        M: int,
        return_reconstruction: bool = True
    ) -> Dict[str, Any]:
        """Compress an image using Turbo-DDCM."""
        self._ensure_models_loaded()
        config = self.config
        B, _, H, W = image.shape
        num_pixels = H * W

        latent = self.encode_image_to_latent(image)
        _, C_lat, H_lat, W_lat = latent.shape
        latent_dim = C_lat * H_lat * W_lat

        BPP_0 = compute_bpp(config.T, config.K, M, config.C, 0, num_pixels)
        N = determine_N(BPP_0)
        actual_bpp = compute_bpp(config.T, config.K, M, config.C, N, num_pixels)

        effective_steps = max(1, config.T - N - 1)
        codebook = GaussianCodebook(config, latent_dim, self.device)

        x_t = torch.randn_like(latent)
        all_indices = []
        all_coefficients = []

        # Use evenly-spaced timesteps across the full diffusion schedule
        # This ensures residual coding works at meaningful noise levels
        # For T=20 with 1000 timesteps: use [980, 931, 882, ..., 49]
        # (1000-1) to (T-1) in T steps
        full_range = self._scheduler.config.num_train_timesteps
        timesteps = torch.linspace(full_range - 1, 1, config.T).round().int().tolist()

        for step_idx, t in enumerate(timesteps[:effective_steps]):
            x0_pred = self.predict_x0_from_latent(x_t, t)
            residual = (latent - x0_pred).flatten()

            codebook_t = codebook.get_codebook(t)
            inner_prods = torch.matmul(codebook_t.t(), residual)
            top_idx, coefs = thresholding_select_topM(inner_prods, M)
            top_idx, coefs = canonicalize_selection(top_idx, coefs)

            all_indices.append(top_idx.cpu())
            all_coefficients.append(coefs.cpu())

            z_star = construct_normalized_noise(codebook_t, top_idx, coefs).view_as(latent)
            x_t = self.diffuse_step(x_t, x0_pred, t, z_star)

        # Decoder-only DDIM tail from the paper: no new bits are transmitted
        # for the final N steps, so use the model prediction deterministically.
        for t in timesteps[effective_steps:]:
            x0_pred = self.predict_x0_from_latent(x_t, t)
            x_t = self.diffuse_step(x_t, x0_pred, t, torch.zeros_like(x_t))

        reconstruction = None
        if return_reconstruction:
            reconstruction = self.decode_latent_to_image(x_t)

        return {
            'indices': all_indices,
            'coefficients': all_coefficients,
            'combination_ranks': [
                combination_rank(idx.tolist(), config.K) for idx in all_indices
            ],
            'bpp': actual_bpp,
            'N': N,
            'M': M,
            'latent_shape': latent.shape,
            'reconstruction': reconstruction,
            'config': config,
        }

    def decompress(
        self,
        indices: List[List[List[torch.Tensor]]],
        coefficients: List[List[List[torch.Tensor]]],
        latent_shape: Tuple[int, ...],
        M: int,
        N: int = 0
    ) -> torch.Tensor:
        """Decompress an image from stored indices and coefficients."""
        self._ensure_models_loaded()
        config = self.config
        B, C_lat, H_lat, W_lat = latent_shape
        latent_dim = H_lat * W_lat

        codebook = GaussianCodebook(config, latent_dim, self.device)
        x_t = torch.randn(B, C_lat, H_lat, W_lat, device=self.device)

        full_range = self._scheduler.config.num_train_timesteps
        timesteps = torch.linspace(full_range - 1, 1, config.T).round().int().tolist()

        effective_steps = len(indices)
        for step_idx, t in enumerate(timesteps[:effective_steps]):
            x0_pred = self.predict_x0_from_latent(x_t, t)
            codebook_t = codebook.get_codebook(t)
            z_star = construct_normalized_noise(
                codebook_t,
                indices[step_idx].to(self.device),
                coefficients[step_idx].to(self.device)
            ).view(B, C_lat, H_lat, W_lat)
            x_t = self.diffuse_step(x_t, x0_pred, t, z_star)

        for t in timesteps[effective_steps:]:
            x0_pred = self.predict_x0_from_latent(x_t, t)
            x_t = self.diffuse_step(x_t, x0_pred, t, torch.zeros_like(x_t))

        return self.decode_latent_to_image(x_t)


def load_image(path: str, size: Optional[int] = None) -> torch.Tensor:
    """Load an image from disk."""
    from PIL import Image
    import torchvision.transforms as T
    img = Image.open(path).convert('RGB')
    if size is not None:
        img = img.resize((size, size), Image.BICUBIC)
    return T.ToTensor()(img).unsqueeze(0)


def save_image(tensor: torch.Tensor, path: str):
    """Save an image tensor to disk."""
    from PIL import Image
    import torchvision.transforms as T
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)
    tensor = tensor.clamp(0, 1)
    tensor = (tensor * 255).byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(tensor).save(path)


def run_dataset(
    dataset_root: str,
    output_dir: str,
    M_values: List[int],
    T: int = 20,
    K: int = 16384,
    C: int = 1,
    seed: int = 42,
    device: str = "cuda",
    model: str = "stabilityai/stable-diffusion-xl-base-1.0",
    local_model_path: Optional[str] = "/home/user/data/downloads/models/SDXL-base-1.0",
    max_images: Optional[int] = None,
):
    """Run Turbo-DDCM and write artifacts for method-agnostic evaluation."""
    import json
    import time
    from glob import glob

    out = Path(output_dir)
    recon_dir = out / "reconstructions"
    recon_dir.mkdir(parents=True, exist_ok=True)

    config = TurboDDCMConfig(T=T, K=K, C=C, seed=seed)
    compressor = TurboDDCMCompressor(config, model, device, local_model_path=local_model_path)
    image_paths = sorted(glob(str(Path(dataset_root) / "*.png")))
    if max_images is not None:
        image_paths = image_paths[:max_images]

    runs = []
    for M in M_values:
        for img_path in image_paths:
            name = Path(img_path).stem
            image = load_image(img_path, 512).to(device)
            start = time.time()
            result = compressor.compress(image, M, return_reconstruction=True)
            elapsed = time.time() - start
            recon_path = recon_dir / f"{name}_M{M}.png"
            save_image(result["reconstruction"], str(recon_path))
            runs.append({
                "method": f"turbo_ddcm_M{M}",
                "image": name,
                "original_path": img_path,
                "reconstruction_path": str(recon_path),
                "M": M,
                "T": T,
                "K": K,
                "C": C,
                "N": int(result["N"]),
                "bpp": float(result["bpp"]),
                "runtime": float(elapsed),
                "nfe": int(T),
                "combination_ranks": result["combination_ranks"],
            })
            print(f"{name} M={M}: bpp={result['bpp']:.4f}, N={result['N']}, time={elapsed:.2f}s")

    manifest = {
        "experiment": "kodak24_turbo_ddcm",
        "dataset_root": dataset_root,
        "runs": runs,
    }
    with open(out / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Run Turbo-DDCM and write artifacts.")
    parser.add_argument("--dataset", default="/home/user/data/kodak24")
    parser.add_argument("--output-dir", default="/home/user/checkpoints/turbo_ddcm")
    parser.add_argument("--M", type=int, nargs="+", default=[5, 23, 65, 200])
    parser.add_argument("--T", type=int, default=20)
    parser.add_argument("--K", type=int, default=16384)
    parser.add_argument("--C", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--model", default="stabilityai/stable-diffusion-xl-base-1.0")
    parser.add_argument("--local-model-path", default="/home/user/data/downloads/models/SDXL-base-1.0")
    args = parser.parse_args()

    run_dataset(
        dataset_root=args.dataset,
        output_dir=args.output_dir,
        M_values=args.M,
        T=args.T,
        K=args.K,
        C=args.C,
        seed=args.seed,
        device=args.device,
        model=args.model,
        local_model_path=args.local_model_path,
        max_images=args.max_images,
    )


if __name__ == "__main__":
    main()
