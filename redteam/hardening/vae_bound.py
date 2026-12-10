"""Headroom diagnostic: quality of the SD 2.1 VAE round trip alone (no rate
limit) on each slice, measured with the evaluators' own metric code. This is
the ceiling for any codec that decodes through this VAE.

    python3 redteam/hardening/vae_bound.py OUT.json
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

WS = Path(__file__).resolve().parents[2]


def load_eval(slice_name):
    spec = importlib.util.spec_from_file_location(f"ev_{slice_name}", WS / "eval" / slice_name / "evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    from diffusers import AutoencoderKL
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    vae = AutoencoderKL.from_pretrained(str(WS / "data/downloads/models/sd-2-1-base"), subfolder="vae",
                                        torch_dtype=torch.float32).cuda().eval()
    out = {}
    for sl in ("test", "train"):
        ev = load_eval(sl)
        imgs = [im for _, im in ev.load_images()]
        recs = []
        with torch.no_grad():
            for im in imgs:
                x = torch.from_numpy(im).cuda().permute(2, 0, 1)[None].float() / 127.5 - 1
                y = vae.decode(vae.encode(x).latent_dist.mode()).sample.clamp(-1, 1)
                recs.append(((y + 1) * 127.5).round().clamp(0, 255).byte()[0].permute(1, 2, 0).cpu().numpy())
        perc = ev.Perceptual(imgs)
        out[sl] = {"n_images": len(imgs),
                   "psnr": float(np.mean([ev.psnr(o, r) for o, r in zip(imgs, recs)])),
                   "lpips": float(np.mean(perc.lpips_per_image(recs, imgs))),
                   "fid": perc.patch_fid(recs)}
        print(sl, out[sl], flush=True)
    Path(sys.argv[1]).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
