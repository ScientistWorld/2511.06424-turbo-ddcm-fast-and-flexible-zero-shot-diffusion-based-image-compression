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
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass


@dataclass
class TurboDDCMConfig:
    """Turbo-DDCM configuration."""
    T: int = 20           # Number of diffusion steps
    K: int = 16384       # Codebook size per step
    C: int = 1            # Quantization bits (C=1 gives ±1 coefficients)
    N: int = 0            # Number of DDIM steps at end
    seed: int = 42        # Random seed for reproducible codebooks
    chunk_size: int = 1024 # Stream codebook atoms in chunks to avoid huge allocations


class GaussianCodebook:
    """
    Generates reproducible Gaussian codebooks for each diffusion timestep.
    Uses a shared seed so both encoder and decoder produce identical codebooks.
    """

    def __init__(self, config: TurboDDCMConfig, latent_dim: int, device: str = "cuda"):
        self.config = config
        self.latent_dim = latent_dim
        self.device = device

    def _chunk_seed(self, timestep: int, start: int) -> int:
        """Stable seed for a timestep/chunk pair."""
        return self.config.seed + int(timestep) * 1_000_003 + int(start) * 9_176

    def get_atoms(self, timestep: int, start: int, count: int) -> torch.Tensor:
        """Generate a deterministic, column-normalized atom chunk."""
        gen = torch.Generator(device=self.device)
        gen.manual_seed(self._chunk_seed(timestep, start))
        atoms = torch.randn(
            self.latent_dim,
            count,
            generator=gen,
            device=self.device,
            dtype=torch.float32,
        )
        atoms = atoms / (torch.norm(atoms, dim=0, keepdim=True) + 1e-10)
        return atoms

    def iter_chunks(self, timestep: int):
        """Yield deterministic chunks of the K-atom Gaussian codebook."""
        for start in range(0, self.config.K, self.config.chunk_size):
            count = min(self.config.chunk_size, self.config.K - start)
            yield start, self.get_atoms(timestep, start, count)

    def select_topM(self, timestep: int, residual: torch.Tensor, M: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Thresholding selection over a streamed Gaussian codebook."""
        residual = residual.flatten().float()
        top_values = None
        top_indices = None
        top_coefficients = None
        M = min(M, self.config.K)

        for start, atoms in self.iter_chunks(timestep):
            inner_products = torch.matmul(atoms.t(), residual)
            local_values, local_pos = torch.topk(torch.abs(inner_products), min(M, atoms.shape[1]))
            local_indices = local_pos + start
            local_coeffs = torch.sign(inner_products[local_pos])
            local_coeffs = torch.where(local_coeffs == 0, torch.ones_like(local_coeffs), local_coeffs)

            if top_values is None:
                top_values = local_values
                top_indices = local_indices
                top_coefficients = local_coeffs
            else:
                merged_values = torch.cat([top_values, local_values], dim=0)
                merged_indices = torch.cat([top_indices, local_indices], dim=0)
                merged_coeffs = torch.cat([top_coefficients, local_coeffs], dim=0)
                keep_values, keep_pos = torch.topk(merged_values, M)
                top_values = keep_values
                top_indices = merged_indices[keep_pos]
                top_coefficients = merged_coeffs[keep_pos]

        return canonicalize_selection(top_indices, top_coefficients)

    def construct_normalized_noise(
        self,
        timestep: int,
        indices: torch.Tensor,
        coefficients: torch.Tensor
    ) -> torch.Tensor:
        """Construct z* from selected atom indices without materializing the full codebook."""
        indices = indices.to(self.device).long()
        coefficients = coefficients.to(self.device).float()
        combined = torch.zeros(self.latent_dim, device=self.device, dtype=torch.float32)

        chunk_size = self.config.chunk_size
        chunk_starts = torch.div(indices, chunk_size, rounding_mode="floor") * chunk_size
        for start in torch.unique(chunk_starts).tolist():
            mask = chunk_starts == start
            local_indices = indices[mask] - start
            count = min(chunk_size, self.config.K - start)
            atoms = self.get_atoms(timestep, int(start), count)
            combined += torch.matmul(atoms[:, local_indices], coefficients[mask])

        std = torch.std(combined)
        if std < 1e-8:
            std = torch.tensor(1.0, device=self.device, dtype=combined.dtype)
        return combined / std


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


def diffusion_timesteps(num_train_timesteps: int, T: int) -> List[int]:
    """Evenly-spaced descending diffusion timesteps used by Turbo-DDCM."""
    return torch.linspace(num_train_timesteps - 1, 1, T).round().int().tolist()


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
        self._tokenizer_2 = None
        self._null_emb = None
        self._null_pooled = None
        self._null_time_ids = None
        self._latent_scale_factor = None
        self._torch_dtype = torch.float16 if device.startswith("cuda") else torch.float32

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
        self._tokenizer_2 = CLIPTokenizer.from_pretrained(model_to_load, subfolder="tokenizer_2")

        self._text_encoder = CLIPTextModel.from_pretrained(
            model_to_load, subfolder="text_encoder", torch_dtype=self._torch_dtype
        ).to(device)

        # Load second text encoder for SDXL
        self._text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(
            model_to_load, subfolder="text_encoder_2", torch_dtype=self._torch_dtype
        ).to(device)

        # Keep the VAE in fp32. SDXL VAE encode/decode can produce NaNs in
        # fp16 on some inputs, which silently collapses atom selection.
        self._vae = AutoencoderKL.from_pretrained(
            model_to_load, subfolder="vae", torch_dtype=torch.float32
        ).to(device)

        self._unet = UNet2DConditionModel.from_pretrained(
            model_to_load, subfolder="unet", torch_dtype=self._torch_dtype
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
        null_tokens_2 = self._tokenizer_2(
            "", return_tensors="pt",
            padding="max_length", max_length=77, truncation=True
        ).input_ids.to(device)

        with torch.no_grad():
            self._null_emb = self._text_encoder(null_tokens)[0]

            # For SDXL: need concatenated embeddings from both text encoders
            # SDXL UNet expects encoder_hidden_states of shape (B, 77, 2048) = 768 + 1280
            if self._text_encoder_2 is not None:
                text_2 = self._text_encoder_2(null_tokens_2)
                emb2 = text_2.last_hidden_state
                self._null_emb = torch.cat([self._null_emb, emb2], dim=-1)
                self._null_pooled = text_2.text_embeds
                # time_ids = [original_size(2) + crops_coords_top_left(2) + target_size(2)]
                self._null_time_ids = torch.tensor(
                    [[512, 512, 0, 0, 512, 512]], device=device, dtype=self._torch_dtype
                )

        print(f"Models loaded. Latent scale factor: {self._latent_scale_factor}")

    def encode_image_to_latent(self, image: torch.Tensor) -> torch.Tensor:
        """Encode RGB image [0, 1] to latent representation."""
        self._ensure_models_loaded()
        image_01 = image.clamp(0, 1).to(device=self.device, dtype=torch.float32)
        image_n1p1 = image_01 * 2.0 - 1.0
        with torch.no_grad():
            latent_dist = self._vae.encode(image_n1p1).latent_dist
            latent = latent_dist.mode() if hasattr(latent_dist, "mode") else latent_dist.mean
            latent = latent * self._latent_scale_factor
        if not torch.isfinite(latent).all():
            finite_fraction = torch.isfinite(latent).float().mean().item()
            raise FloatingPointError(
                f"Non-finite VAE latent after encoding; finite_fraction={finite_fraction:.6f}"
            )
        return latent

    def decode_latent_to_image(self, latent: torch.Tensor) -> torch.Tensor:
        """Decode latent to RGB image."""
        self._ensure_models_loaded()
        latent_unscaled = (latent / self._latent_scale_factor).to(device=self.device, dtype=torch.float32)
        with torch.no_grad():
            image = self._vae.decode(latent_unscaled).sample
        if not torch.isfinite(image).all():
            finite_fraction = torch.isfinite(image).float().mean().item()
            raise FloatingPointError(
                f"Non-finite VAE image after decoding; finite_fraction={finite_fraction:.6f}"
            )
        image = (image / 2.0 + 0.5).clamp(0, 1)
        return image

    def predict_x0_from_latent(self, noisy_latent: torch.Tensor, timestep: int) -> torch.Tensor:
        """Predict x_0 from noisy latent at given timestep."""
        self._ensure_models_loaded()
        noisy_for_model = noisy_latent.to(device=self.device, dtype=self._torch_dtype)
        t_tensor = torch.tensor([timestep], device=self.device, dtype=torch.long)
        with torch.no_grad():
            if self._null_time_ids is not None:
                # SDXL with additional embeddings
                added_cond_kwargs = {
                    "text_embeds": self._null_pooled,
                    "time_ids": self._null_time_ids,
                }
                model_pred = self._unet(
                    noisy_for_model, t_tensor,
                    encoder_hidden_states=self._null_emb,
                    added_cond_kwargs=added_cond_kwargs,
                ).sample
            else:
                model_pred = self._unet(
                    noisy_for_model, t_tensor, encoder_hidden_states=self._null_emb
                ).sample
        noisy_f32 = noisy_for_model.float()
        model_pred_f32 = model_pred.float()
        alpha_prod_t = self._scheduler.alphas_cumprod[timestep].to(self.device, dtype=torch.float32)
        x0_pred = (
            noisy_f32 - (1.0 - alpha_prod_t).sqrt() * model_pred_f32
        ) / alpha_prod_t.sqrt().clamp(min=1e-8)
        return x0_pred

    def diffuse_step(
        self,
        x_t: torch.Tensor,
        x0_pred: torch.Tensor,
        timestep: int,
        prev_timestep: int,
        z_star: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """Reverse transition on the selected coarse schedule.

        For coded Turbo-DDCM steps, use the DDCM/DDPM posterior-mean update
        from Eqs. 3 and 11 of the paper, replacing the stochastic Gaussian
        sample with the transmitted multi-atom codebook noise. For the final
        untransmitted tail, fall back to deterministic DDIM sampling.
        """
        x_t_f32 = x_t.float()
        x0_pred_f32 = x0_pred.float()
        alpha_bar_t = self._scheduler.alphas_cumprod[timestep].to(self.device, dtype=torch.float32)
        if prev_timestep <= 0:
            alpha_bar_prev = torch.tensor(1.0, device=self.device, dtype=torch.float32)
        else:
            alpha_bar_prev = self._scheduler.alphas_cumprod[prev_timestep].to(self.device, dtype=torch.float32)

        eps_pred = (x_t_f32 - alpha_bar_t.sqrt() * x0_pred_f32) / (1.0 - alpha_bar_t).sqrt().clamp(min=1e-8)
        if z_star is None:
            x_prev = alpha_bar_prev.sqrt() * x0_pred_f32 + (1.0 - alpha_bar_prev).sqrt() * eps_pred
        else:
            alpha_step = (alpha_bar_t / alpha_bar_prev.clamp(min=1e-8)).clamp(max=1.0)
            mean_x0_coeff = (
                alpha_bar_prev.sqrt()
                * (1.0 - alpha_step)
                / (1.0 - alpha_bar_t).clamp(min=1e-8)
            )
            mean_xt_coeff = (
                alpha_step.sqrt()
                * (1.0 - alpha_bar_prev)
                / (1.0 - alpha_bar_t).clamp(min=1e-8)
            )
            sigma_step = (1.0 - alpha_step).sqrt()
            x_prev = (
                mean_x0_coeff * x0_pred_f32
                + mean_xt_coeff * x_t_f32
                + sigma_step * z_star.to(device=self.device, dtype=torch.float32)
            )
        if not torch.isfinite(x_prev).all():
            raise FloatingPointError(
                f"Non-finite latent after reverse step t={timestep}, prev_t={prev_timestep}"
            )
        return x_prev

    def initial_noise(self, latent_shape: Tuple[int, ...]) -> torch.Tensor:
        """Shared starting noise regenerated by both encoder and decoder."""
        gen = torch.Generator(device=self.device)
        gen.manual_seed(self.config.seed + 999_983)
        return torch.randn(
            latent_shape,
            generator=gen,
            device=self.device,
            dtype=self._torch_dtype,
        )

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

        x_t = self.initial_noise(tuple(latent.shape))
        all_indices = []
        all_coefficients = []
        selection_summaries = []

        full_range = self._scheduler.config.num_train_timesteps
        timesteps = diffusion_timesteps(full_range, config.T)

        for step_idx, t in enumerate(timesteps[:effective_steps]):
            x0_pred = self.predict_x0_from_latent(x_t, t)
            if not torch.isfinite(x0_pred).all():
                raise FloatingPointError(f"Non-finite x0 prediction during compression at t={t}")
            residual = (latent.float() - x0_pred.float()).flatten()
            if not torch.isfinite(residual).all():
                latent_finite = torch.isfinite(latent).float().mean().item()
                x0_finite = torch.isfinite(x0_pred).float().mean().item()
                raise FloatingPointError(
                    f"Non-finite residual during compression at t={t}; "
                    f"latent_finite_fraction={latent_finite:.6f}, "
                    f"x0_finite_fraction={x0_finite:.6f}"
                )
            top_idx, coefs = codebook.select_topM(t, residual, M)

            all_indices.append(top_idx.cpu())
            all_coefficients.append(coefs.cpu())
            selection_summaries.append({
                "timestep": int(t),
                "min_index": int(top_idx.min().item()),
                "max_index": int(top_idx.max().item()),
                "first_indices": [int(v) for v in top_idx[: min(5, top_idx.numel())].tolist()],
                "residual_norm": float(torch.linalg.vector_norm(residual).item()),
                "x0_abs_max": float(x0_pred.float().abs().max().item()),
                "latent_abs_max": float(latent.float().abs().max().item()),
            })

            z_star = codebook.construct_normalized_noise(t, top_idx, coefs).view_as(latent)
            prev_t = timesteps[step_idx + 1] if step_idx + 1 < len(timesteps) else 0
            x_t = self.diffuse_step(x_t, x0_pred, t, prev_t, z_star)

        reconstruction = None
        if return_reconstruction:
            reconstruction = self.decompress(
                all_indices,
                all_coefficients,
                tuple(latent.shape),
                M,
                N,
            )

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
            'nfe': effective_steps + config.T,
            'selection_summaries': selection_summaries,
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
        latent_dim = C_lat * H_lat * W_lat

        codebook = GaussianCodebook(config, latent_dim, self.device)
        x_t = self.initial_noise(tuple(latent_shape))

        full_range = self._scheduler.config.num_train_timesteps
        timesteps = diffusion_timesteps(full_range, config.T)

        effective_steps = len(indices)
        for step_idx, t in enumerate(timesteps[:effective_steps]):
            x0_pred = self.predict_x0_from_latent(x_t, t)
            if not torch.isfinite(x0_pred).all():
                raise FloatingPointError(f"Non-finite x0 prediction during decompression at t={t}")
            z_star = codebook.construct_normalized_noise(
                t,
                indices[step_idx].to(self.device),
                coefficients[step_idx].to(self.device)
            ).view(B, C_lat, H_lat, W_lat)
            prev_t = timesteps[step_idx + 1] if step_idx + 1 < len(timesteps) else 0
            x_t = self.diffuse_step(x_t, x0_pred, t, prev_t, z_star)

        for tail_idx, t in enumerate(timesteps[effective_steps:], start=effective_steps):
            x0_pred = self.predict_x0_from_latent(x_t, t)
            if not torch.isfinite(x0_pred).all():
                raise FloatingPointError(f"Non-finite tail x0 prediction during decompression at t={t}")
            prev_t = timesteps[tail_idx + 1] if tail_idx + 1 < len(timesteps) else 0
            x_t = self.diffuse_step(x_t, x0_pred, t, prev_t, None)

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
    tensor = tensor.detach().clamp(0, 1)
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
    resume: bool = False,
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

    manifest_path = out / "manifest.json"
    runs = []
    if resume and manifest_path.exists():
        with open(manifest_path) as f:
            existing_manifest = json.load(f)
        runs = list(existing_manifest.get("runs", []))

    manifest = {
        "experiment": "kodak24_turbo_ddcm",
        "dataset_root": dataset_root,
        "runs": runs,
    }
    completed = {
        (run["method"], run["image"])
        for run in runs
        if Path(run.get("reconstruction_path", "")).exists()
    }

    def write_manifest() -> None:
        manifest_tmp = out / "manifest.json.tmp"
        with open(manifest_tmp, "w") as f:
            json.dump(manifest, f, indent=2, allow_nan=False)
        manifest_tmp.replace(out / "manifest.json")

    write_manifest()
    for M in M_values:
        for img_path in image_paths:
            name = Path(img_path).stem
            method_name = f"turbo_ddcm_M{M}"
            if resume and (method_name, name) in completed:
                print(f"{name} M={M}: skipping existing artifact", flush=True)
                continue
            image = load_image(img_path, 512).to(device)
            start = time.time()
            result = compressor.compress(image, M, return_reconstruction=True)
            elapsed = time.time() - start
            recon_path = recon_dir / f"{name}_M{M}.png"
            save_image(result["reconstruction"], str(recon_path))
            runs.append({
                "method": method_name,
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
                "nfe": int(result["nfe"]),
                "combination_ranks": result["combination_ranks"],
                "selection_summaries": result["selection_summaries"],
            })
            print(
                f"{name} M={M}: bpp={result['bpp']:.4f}, "
                f"N={result['N']}, nfe={result['nfe']}, time={elapsed:.2f}s",
                flush=True,
            )
            completed.add((method_name, name))
            write_manifest()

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
    parser.add_argument("--resume", action="store_true", help="Skip completed artifacts in an existing manifest.")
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
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
