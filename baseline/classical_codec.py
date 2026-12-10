"""Simple non-diffusion baselines with the gym's codec interface.

    python3 baseline/classical_codec.py webp encode|decode IN_DIR OUT_DIR MAX_BYTES
    python3 baseline/classical_codec.py gray encode|decode IN_DIR OUT_DIR MAX_BYTES

webp: downsample the image, compress it with WebP and upsample it again at the
      decoder. The encoder searches the downsampling size and the WebP quality
      for the highest PSNR whose file (plus a 1-byte size header) fits the
      budget. A rate-distortion-optimised classical codec.
gray: a zero-byte bitstream; the decoder outputs a uniform mid-gray image.
"""

import io
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

IMG = 512
SIZES = [32, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512]


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 10 * math.log10(255.0 ** 2 / max(mse, 1e-10))


def _webp(img: Image.Image, size: int, q: int) -> bytes:
    buf = io.BytesIO()
    img.resize((size, size), Image.LANCZOS).save(buf, format="WEBP", quality=q, method=6)
    return buf.getvalue()


def _up(data: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as im:
        return np.asarray(im.convert("RGB").resize((IMG, IMG), Image.BICUBIC), dtype=np.uint8)


def webp_encode(arr: np.ndarray, max_bytes: int) -> bytes:
    img = Image.fromarray(arr)
    best = (-1.0, b"")
    for si, size in enumerate(SIZES):
        lo, hi, fit = 0, 100, None
        while lo <= hi:  # largest quality that fits
            q = (lo + hi) // 2
            data = _webp(img, size, q)
            if len(data) + 1 <= max_bytes:
                fit, lo = data, q + 1
            else:
                hi = q - 1
        if fit is None:
            continue
        p = _psnr(_up(fit), arr)
        if p > best[0]:
            best = (p, bytes([si]) + fit)
    return best[1]


def webp_decode(data: bytes) -> np.ndarray:
    if not data:
        return np.full((IMG, IMG, 3), 128, np.uint8)
    return _up(data[1:])


def main() -> None:
    kind, mode, src, dst, max_bytes = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), int(sys.argv[5])
    dst.mkdir(parents=True, exist_ok=True)
    if mode == "encode":
        for f in sorted(src.glob("*.png")):
            arr = np.asarray(Image.open(f).convert("RGB"), dtype=np.uint8)
            data = webp_encode(arr, max_bytes) if kind == "webp" else b""
            (dst / f"{f.stem}.bin").write_bytes(data)
    else:
        for f in sorted(src.glob("*.bin")):
            data = f.read_bytes()
            rec = webp_decode(data) if kind == "webp" else np.full((IMG, IMG, 3), 128, np.uint8)
            Image.fromarray(rec).save(dst / f"{f.stem}.png")


if __name__ == "__main__":
    main()
