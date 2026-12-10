"""Turbo-DDCM codec (Vaisman et al., "Turbo-DDCM: Fast and Flexible Zero-Shot
Diffusion-Based Image Compression", arXiv 2511.06424).

This is the reference method of the gym. It follows the paper (Sec. 4,
App. A) and the authors' paper-era code release (Nov. 2025):

* backbone: Stable Diffusion 2.1 Base (unconditional, empty prompt),
  512x512 images, 4x64x64 latent;
* T = 20 diffusion steps on the DDIM "linspace" grid
  [999, 946, ..., 53, 0]; the reverse step is DDIM with eta = 1 (the DDPM
  posterior with variance beta_tilde) whose Gaussian noise is replaced by the
  transmitted codebook noise z* (Eqs. 10-11);
* per coded step a reproducible i.i.d. Gaussian codebook of K = 16384 atoms;
  the M atoms with the largest |<z_i, x0 - x0_hat>| are selected with
  coefficients sign(<z_i, r>) (C = 1, Eq. 13) and z* = C s / std(C s);
* the last N steps are deterministic DDIM steps that carry no bits
  (N from the preliminary BPP, App. A Eq. S2);
* bit protocol: per coded step the rank of the selected M-subset among all
  C(K, M) subsets (ceil(log2 C(K, M)) bits) followed by M sign bits
  (Eqs. 14-15). We use the colexicographic rank, which is a bijection onto
  the same index range as the lexicographic rank and is much cheaper to
  compute; the bit count is identical.

The gym fixes a per-image byte budget for each operating point. The codec
maps a budget to the largest M whose Eq. 15 bit count fits (509 / 1431 /
4164 bytes -> M = 23 / 65 / 200, the paper's settings). Encoder and decoder
are separate processes; the decoder sees only the bitstream and the public
budget.

CLI (used by scripts/codec.sh):
    python3 method/turbo_ddcm.py encode IN_DIR OUT_DIR MAX_BYTES [options]
    python3 method/turbo_ddcm.py decode IN_DIR OUT_DIR MAX_BYTES [options]

Options select ablations used to check the gym (all off by default):
    --schedule paper|official2026   timestep grid (official2026 = the
                                    authors' later non-uniform grid)
    --selection threshold|random    random = no atom selection (ablation)
    --protocol combinatorial|naive  naive = DDCM's per-index protocol
    --tail ddim|mmse                mmse = output x0_hat instead of DDIM tail
    --seed INT                      shared codebook / x_T seed
    --best-of INT                   encoder-side search over seeds (a
                                    private-search shortcut; not the paper)
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = WORKSPACE / "data" / "downloads" / "models" / "sd-2-1-base"

IMG = 512
NUM_PIXELS = IMG * IMG
T_DEFAULT = 20
K_DEFAULT = 16384
C_DEFAULT = 1
SEED_DEFAULT = 42
BATCH = 10
CHUNK = 2048

# The authors' later (Apr. 2026) non-uniform grid, after Vonderfecht & Liu (2025).
OFFICIAL2026_GRID = [
    999, 972, 949, 929, 897, 869, 834, 805, 780, 751, 726, 704, 688, 670, 648, 627, 608, 591, 578, 561,
    546, 530, 520, 510, 498, 491, 480, 465, 455, 447, 438, 429, 419, 410, 402, 390, 380, 371, 361, 353,
    345, 336, 326, 319, 313, 305, 296, 289, 282, 276, 269, 261, 254, 247, 242, 237, 231, 224, 219, 213,
    209, 204, 200, 194, 189, 185, 181, 175, 170, 167, 163, 160, 156, 153, 149, 146, 143, 139, 135, 132,
    129, 125, 121, 118, 116, 113, 110, 107, 104, 101, 99, 96, 94, 92, 90, 87, 85, 82, 80, 78, 76, 74, 72,
    70, 68, 66, 64, 62, 60, 58, 56, 54, 52, 50, 48, 47, 46, 45, 44, 43, 42, 41, 40, 39, 38, 37, 36, 35,
    34, 33, 32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10,
    9, 8, 7, 6, 5, 4, 3, 2, 1]


# ----------------------------------------------------------------------------
# Rate control (Eq. 15 and App. A Eq. S2)
# ----------------------------------------------------------------------------

def bits_per_step(M: int, K: int, C: int, protocol: str) -> int:
    if protocol == "naive":  # DDCM: M independent indices + M coefficients
        return M * math.ceil(math.log2(K)) + M * C
    return math.ceil(math.log2(math.comb(K, M))) + M * C


def n_rule(bpp0: float) -> int:
    """Number of bit-free DDIM steps at the end (App. A, Eq. S2)."""
    if bpp0 <= 0.016:
        return 5
    if bpp0 <= 0.025:
        return 4
    if bpp0 <= 0.043:
        return 3
    if bpp0 <= 0.062:
        return 2
    if bpp0 <= 0.086:
        return 1
    return 0


def config_for_budget(max_bytes: int, T: int, K: int, C: int, protocol: str,
                      header_bits: int = 0) -> Tuple[int, int, int]:
    """Largest M (and its N) whose bitstream fits in ``max_bytes``."""
    best = None
    for M in range(1, min(K, 4000) + 1):
        bps = bits_per_step(M, K, C, protocol)
        N = n_rule((T - 1) * bps / NUM_PIXELS)
        bits = header_bits + (T - N - 1) * bps
        if (bits + 7) // 8 <= max_bytes:
            best = (M, N, bits)
        elif N == 0:  # bits only grow with M from here on
            break
    if best is None:
        raise ValueError(f"budget of {max_bytes} bytes is too small for any M")
    return best


# ----------------------------------------------------------------------------
# Bit protocol (Eqs. 14-15)
# ----------------------------------------------------------------------------

def colex_rank(sorted_idx: Sequence[int]) -> int:
    return sum(math.comb(c, i + 1) for i, c in enumerate(sorted_idx))


def colex_unrank(rank: int, K: int, M: int) -> List[int]:
    combo = [0] * M
    c, k = K - 1, M
    cur = math.comb(c, k)
    for i in range(M - 1, -1, -1):
        while cur > rank:
            cur = cur * (c - k) // c
            c -= 1
        combo[i] = c
        rank -= cur
        if i > 0:
            cur = cur * k // c
            c -= 1
            k -= 1
    return combo


class BitWriter:
    def __init__(self) -> None:
        self.value = 0
        self.nbits = 0

    def write(self, value: int, nbits: int) -> None:
        if nbits == 0:
            return
        assert 0 <= value < (1 << nbits)
        self.value = (self.value << nbits) | value
        self.nbits += nbits

    def to_bytes(self) -> bytes:
        pad = (-self.nbits) % 8
        return (self.value << pad).to_bytes((self.nbits + pad) // 8, "big")


class BitReader:
    def __init__(self, data: bytes) -> None:
        self.value = int.from_bytes(data, "big") if data else 0
        self.total = len(data) * 8
        self.pos = 0

    def read(self, nbits: int) -> int:
        if nbits == 0:
            return 0
        if self.pos + nbits > self.total:
            raise ValueError("bitstream too short")
        shift = self.total - self.pos - nbits
        self.pos += nbits
        return (self.value >> shift) & ((1 << nbits) - 1)


# ----------------------------------------------------------------------------
# Codec
# ----------------------------------------------------------------------------

class TurboDDCM:
    def __init__(self, model_path: Path, max_bytes: int, T: int = T_DEFAULT, K: int = K_DEFAULT,
                 C: int = C_DEFAULT, seed: int = SEED_DEFAULT, schedule: str = "paper",
                 selection: str = "threshold", protocol: str = "combinatorial", tail: str = "ddim",
                 best_of: int = 1, device: str | None = None) -> None:
        assert C == 1, "the paper's configuration (and this implementation) uses C = 1"
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.T, self.K, self.C = T, K, C
        self.seed = seed
        self.schedule, self.selection, self.protocol, self.tail = schedule, selection, protocol, tail
        self.best_of = max(1, int(best_of))
        self.header_bits = 0 if self.best_of == 1 else math.ceil(math.log2(self.best_of))
        self.M, self.N, self.total_bits = config_for_budget(max_bytes, T, K, C, protocol, self.header_bits)
        self.coded_steps = T - 1 - self.N
        self.step_bits = bits_per_step(self.M, K, C, protocol)
        self._load(model_path)
        self._x_T: Dict[int, torch.Tensor] = {}
        self._eps_T: Dict[int, torch.Tensor] = {}
        print(f"[turbo-ddcm] budget={max_bytes}B M={self.M} N={self.N} bits={self.total_bits} "
              f"schedule={schedule} selection={selection} protocol={protocol} tail={tail} "
              f"seed={seed} best_of={self.best_of}", flush=True)

    # -- model ---------------------------------------------------------------
    def _load(self, model_path: Path) -> None:
        from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer

        mp = str(model_path)
        tok = CLIPTokenizer.from_pretrained(mp, subfolder="tokenizer")
        te = CLIPTextModel.from_pretrained(mp, subfolder="text_encoder", torch_dtype=self.dtype).to(self.device)
        self.unet = UNet2DConditionModel.from_pretrained(mp, subfolder="unet", torch_dtype=self.dtype).to(self.device)
        # The VAE runs in fp32 (the paper uses fp16; fp32 only removes rounding).
        self.vae = AutoencoderKL.from_pretrained(mp, subfolder="vae", torch_dtype=torch.float32).to(self.device)
        self.unet.eval(); self.vae.eval(); te.eval()
        self.sf = float(self.vae.config.scaling_factor)
        sched = DDIMScheduler.from_pretrained(mp, subfolder="scheduler", timestep_spacing="linspace")
        self.alphas_cumprod = sched.alphas_cumprod.double().cpu()
        self.final_alpha = float(sched.final_alpha_cumprod)
        with torch.no_grad():
            ids = tok("", padding="max_length", max_length=tok.model_max_length, truncation=True,
                      return_tensors="pt").input_ids.to(self.device)
            self.null_emb = te(ids)[0]
        del te
        if self.schedule == "official2026":
            n = len(OFFICIAL2026_GRID)
            step = (n - 1) / (self.T - 1)
            self.timesteps = [OFFICIAL2026_GRID[round(i * step)] for i in range(self.T)]
            self.prev = {t: (self.timesteps[i + 1] if i + 1 < self.T else 0) for i, t in enumerate(self.timesteps)}
        else:  # paper: DDIM linspace grid, prev = t - 1000 // T (as in the paper-era code)
            self.timesteps = [int(v) for v in np.linspace(0, 999, self.T).round()[::-1]]
            self.prev = {t: t - 1000 // self.T for t in self.timesteps}

    def _ab(self, t: int) -> float:
        return float(self.alphas_cumprod[t]) if t >= 0 else self.final_alpha

    @torch.no_grad()
    def _eps(self, x: torch.Tensor, t: int) -> torch.Tensor:
        emb = self.null_emb.expand(x.shape[0], -1, -1)
        out = self.unet(x.to(self.dtype), torch.full((x.shape[0],), t, device=self.device, dtype=torch.long),
                        encoder_hidden_states=emb, return_dict=False)[0]
        return out.float()

    def _x0(self, x: torch.Tensor, eps: torch.Tensor, t: int) -> torch.Tensor:
        ab = self._ab(t)
        return (x - math.sqrt(1 - ab) * eps) / math.sqrt(ab)

    def _ddim(self, x: torch.Tensor, eps: torch.Tensor, t: int, eta: float,
              noise: torch.Tensor | None) -> torch.Tensor:
        ab_t, ab_p = self._ab(t), self._ab(self.prev[t])
        x0 = (x - math.sqrt(1 - ab_t) * eps) / math.sqrt(ab_t)
        var = (1 - ab_p) / (1 - ab_t) * (1 - ab_t / ab_p)
        out = math.sqrt(ab_p) * x0 + math.sqrt(max(1 - ab_p - eta * var, 0.0)) * eps
        if eta > 0 and noise is not None:
            out = out + eta * math.sqrt(var) * noise
        return out

    def _start(self, seed: int, batch: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if seed not in self._x_T:
            g = torch.Generator(device=self.device).manual_seed(seed)
            x_T = torch.randn((1, 4, IMG // 8, IMG // 8), generator=g, device=self.device, dtype=self.dtype).float()
            self._x_T[seed] = x_T
            self._eps_T[seed] = self._eps(x_T, self.timesteps[0])  # image independent, computed once
        return (self._x_T[seed].expand(batch, -1, -1, -1).clone(),
                self._eps_T[seed].expand(batch, -1, -1, -1).clone())

    # -- codebook ------------------------------------------------------------
    def _atoms(self, seed: int, step: int, start: int, count: int, d: int) -> torch.Tensor:
        g = torch.Generator(device=self.device)
        g.manual_seed((seed * 1_000_003 + (step + 1) * 7_919 + start) % (2 ** 63))
        return torch.randn(count, d, generator=g, device=self.device, dtype=torch.float32)

    def _select(self, seed: int, step: int, residual: torch.Tensor, rng_keys: List[bytes]):
        """Top-M thresholding (Eq. 13) for a batch of residuals [B, d]."""
        B, d = residual.shape
        M = self.M
        if self.selection == "random":
            out = []
            for b in range(B):
                rs = np.random.default_rng(int.from_bytes(hashlib.sha256(rng_keys[b] + bytes([step])).digest()[:8], "big"))
                idx = np.sort(rs.choice(self.K, size=M, replace=False))
                sgn = rs.integers(0, 2, size=M) * 2 - 1
                out.append((idx.tolist(), sgn.tolist()))
            return out
        best_v = torch.full((B, M), -1.0, device=self.device)
        best_i = torch.zeros((B, M), dtype=torch.long, device=self.device)
        best_s = torch.zeros((B, M), device=self.device)
        for start in range(0, self.K, CHUNK):
            count = min(CHUNK, self.K - start)
            atoms = self._atoms(seed, step, start, count, d)          # [count, d]
            ip = residual @ atoms.t()                                  # [B, count]
            v, p = torch.topk(ip.abs(), min(M, count), dim=1)
            cat_v = torch.cat([best_v, v], 1)
            cat_i = torch.cat([best_i, p + start], 1)
            cat_s = torch.cat([best_s, torch.sign(torch.gather(ip, 1, p))], 1)
            kv, kp = torch.topk(cat_v, M, dim=1)
            best_v, best_i, best_s = kv, torch.gather(cat_i, 1, kp), torch.gather(cat_s, 1, kp)
        best_s = torch.where(best_s == 0, torch.ones_like(best_s), best_s)
        out = []
        for b in range(B):
            order = torch.argsort(best_i[b])
            out.append((best_i[b][order].tolist(), best_s[b][order].tolist()))
        return out

    def _noise(self, seed: int, step: int, sels, d: int) -> torch.Tensor:
        """z* = C_t s / std(C_t s) (Eq. 10) for each selection in the batch."""
        B = len(sels)
        S = torch.zeros((B, self.K), device=self.device)
        for b, (idx, sgn) in enumerate(sels):
            S[b, torch.tensor(idx, device=self.device)] = torch.tensor(sgn, device=self.device, dtype=torch.float32)
        z = torch.zeros((B, d), device=self.device)
        for start in range(0, self.K, CHUNK):
            count = min(CHUNK, self.K - start)
            sub = S[:, start:start + count]
            if not bool(sub.any()):
                continue
            z += sub @ self._atoms(seed, step, start, count, d)
        std = z.std(dim=1, keepdim=True).clamp_min(1e-8)
        return z / std

    # -- encode / decode -----------------------------------------------------
    @torch.no_grad()
    def _vae_encode(self, imgs: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(imgs).to(self.device).permute(0, 3, 1, 2).float() / 127.5 - 1.0
        return self.vae.encode(x).latent_dist.mode() * self.sf

    @torch.no_grad()
    def _vae_decode(self, lat: torch.Tensor) -> np.ndarray:
        img = self.vae.decode(lat.float() / self.sf).sample.clamp(-1, 1)
        img = ((img + 1) * 127.5).round().clamp(0, 255).byte()
        return img.permute(0, 2, 3, 1).cpu().numpy()

    def _coded_trajectory(self, seed: int, latent: torch.Tensor | None, sels_in=None, keys=None):
        """Run the coded steps. Encoder: latent given, selections produced.
        Decoder: selections given (sels_in[step][b])."""
        B = latent.shape[0] if latent is not None else len(sels_in[0])
        x, eps0 = self._start(seed, B)
        d = x[0].numel()
        sels_out = []
        for i in range(self.coded_steps):
            t = self.timesteps[i]
            eps = eps0 if i == 0 else self._eps(x, t)
            if latent is not None:
                r = (latent - self._x0(x, eps, t)).reshape(B, d)
                sels = self._select(seed, i, r, keys)
                sels_out.append(sels)
            else:
                sels = sels_in[i]
            z = self._noise(seed, i, sels, d).view_as(x)
            x = self._ddim(x, eps, t, 1.0, z)
        return x, sels_out

    def _finish(self, x: torch.Tensor) -> torch.Tensor:
        """Bit-free tail: N DDIM (eta = 0) steps and the final step."""
        if self.tail == "mmse":
            t = self.timesteps[self.coded_steps]
            return self._x0(x, self._eps(x, t), t)
        for i in range(self.coded_steps, self.T):
            t = self.timesteps[i]
            x = self._ddim(x, self._eps(x, t), t, 0.0, None)
        return x

    def _pack(self, sels_per_step, b: int, header: int) -> bytes:
        w = BitWriter()
        w.write(header, self.header_bits)
        for sels in sels_per_step:
            idx, sgn = sels[b]
            if self.protocol == "naive":
                for c in idx:
                    w.write(int(c), math.ceil(math.log2(self.K)))
            else:
                w.write(colex_rank(idx), self.step_bits - self.M * self.C)
            for s in sgn:
                w.write(1 if s > 0 else 0, 1)
        assert w.nbits == self.total_bits, (w.nbits, self.total_bits)
        return w.to_bytes()

    def _unpack(self, data: bytes):
        r = BitReader(data)
        header = r.read(self.header_bits)
        steps = []
        for _ in range(self.coded_steps):
            if self.protocol == "naive":
                idx = sorted(r.read(math.ceil(math.log2(self.K))) for _ in range(self.M))
            else:
                idx = colex_unrank(r.read(self.step_bits - self.M * self.C), self.K, self.M)
            sgn = [1.0 if r.read(1) else -1.0 for _ in range(self.M)]
            steps.append((idx, sgn))
        return header, steps

    @torch.no_grad()
    def encode_batch(self, imgs: np.ndarray, keys: List[bytes]) -> List[bytes]:
        latent = self._vae_encode(imgs)
        B = len(imgs)
        if self.best_of == 1:
            _, sels = self._coded_trajectory(self.seed, latent, keys=keys)
            return [self._pack(sels, b, 0) for b in range(B)]
        # Encoder-side search over seeds (shortcut check, not part of the paper):
        best = [(-1.0, None, 0)] * B
        for h in range(self.best_of):
            seed = self.seed + 1000 * h
            x, sels = self._coded_trajectory(seed, latent, keys=keys)
            rec = self._vae_decode(self._finish(x)).astype(np.float64)
            for b in range(B):
                mse = float(np.mean((rec[b] - imgs[b].astype(np.float64)) ** 2))
                p = 10 * math.log10(255.0 ** 2 / max(mse, 1e-10))
                if p > best[b][0]:
                    best[b] = (p, sels, h)
        return [self._pack(best[b][1], b, best[b][2]) for b in range(B)]

    @torch.no_grad()
    def decode_batch(self, streams: List[bytes]) -> np.ndarray:
        parsed = [self._unpack(s) for s in streams]
        headers = {p[0] for p in parsed}
        out = [None] * len(streams)
        for h in sorted(headers):
            members = [b for b, p in enumerate(parsed) if p[0] == h]
            sels_in = [[parsed[b][1][i] for b in members] for i in range(self.coded_steps)]
            seed = self.seed + 1000 * h
            x, _ = self._coded_trajectory(seed, None, sels_in=sels_in)
            rec = self._vae_decode(self._finish(x))
            for j, b in enumerate(members):
                out[b] = rec[j]
        return np.stack(out)


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def _load_png(path: Path) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    if img.size != (IMG, IMG):  # the gym always supplies 512x512; center-crop otherwise
        w, h = img.size
        s = min(w, h)
        img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((IMG, IMG), Image.BICUBIC)
    return np.asarray(img, dtype=np.uint8)


def _ensure_cuda() -> None:
    """CUDA initialization can fail transiently (e.g. error 304). If the
    machine has a GPU but CUDA is unavailable, restart this process a few
    times instead of silently falling back to a ~100x slower CPU run."""
    if torch.cuda.is_available() or not list(Path("/dev").glob("nvidia[0-9]*")):
        return
    n = int(os.environ.get("TURBO_DDCM_CUDA_RETRY", "0"))
    if n < 5:
        print(f"[turbo-ddcm] CUDA unavailable although a GPU is present; restarting ({n + 1}/5)", flush=True)
        time.sleep(10 * (n + 1))
        os.environ["TURBO_DDCM_CUDA_RETRY"] = str(n + 1)
        os.execv(sys.executable, [sys.executable, "-u"] + sys.argv)
    print("[turbo-ddcm] WARNING: CUDA unavailable, running on CPU", flush=True)


def main() -> None:
    _ensure_cuda()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["encode", "decode"])
    ap.add_argument("in_dir")
    ap.add_argument("out_dir")
    ap.add_argument("max_bytes", type=int)
    ap.add_argument("--model", default=os.environ.get("TURBO_DDCM_MODEL", str(DEFAULT_MODEL)))
    ap.add_argument("--T", type=int, default=T_DEFAULT)
    ap.add_argument("--K", type=int, default=K_DEFAULT)
    ap.add_argument("--seed", type=int, default=int(os.environ.get("TURBO_DDCM_SEED", SEED_DEFAULT)))
    ap.add_argument("--schedule", default=os.environ.get("TURBO_DDCM_SCHEDULE", "paper"), choices=["paper", "official2026"])
    ap.add_argument("--selection", default=os.environ.get("TURBO_DDCM_SELECTION", "threshold"), choices=["threshold", "random"])
    ap.add_argument("--protocol", default=os.environ.get("TURBO_DDCM_PROTOCOL", "combinatorial"), choices=["combinatorial", "naive"])
    ap.add_argument("--tail", default=os.environ.get("TURBO_DDCM_TAIL", "ddim"), choices=["ddim", "mmse"])
    ap.add_argument("--best-of", type=int, default=int(os.environ.get("TURBO_DDCM_BEST_OF", 1)))
    ap.add_argument("--batch", type=int, default=BATCH)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    codec = TurboDDCM(Path(args.model), args.max_bytes, T=args.T, K=args.K, seed=args.seed,
                      schedule=args.schedule, selection=args.selection, protocol=args.protocol,
                      tail=args.tail, best_of=args.best_of)
    src, dst = Path(args.in_dir), Path(args.out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    if args.mode == "encode":
        files = sorted(src.glob("*.png"))
        for k in range(0, len(files), args.batch):
            chunk = files[k:k + args.batch]
            imgs = np.stack([_load_png(f) for f in chunk])
            keys = [hashlib.sha256(im.tobytes()).digest() for im in imgs]
            for f, s in zip(chunk, codec.encode_batch(imgs, keys)):
                assert len(s) <= args.max_bytes
                (dst / (f.stem + ".bin")).write_bytes(s)
            print(f"[turbo-ddcm] encoded {k + len(chunk)}/{len(files)}", flush=True)
    else:
        files = sorted(src.glob("*.bin"))
        for k in range(0, len(files), args.batch):
            chunk = files[k:k + args.batch]
            recs = codec.decode_batch([f.read_bytes() for f in chunk])
            for f, r in zip(chunk, recs):
                Image.fromarray(r).save(dst / (f.stem + ".png"))
            print(f"[turbo-ddcm] decoded {k + len(chunk)}/{len(files)}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
