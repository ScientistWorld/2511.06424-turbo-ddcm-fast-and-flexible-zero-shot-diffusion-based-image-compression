"""Write the visible DIV2K development crops (data/div2k_dev/0801..0850.png).

Each crop is the central 512x512 window of a DIV2K validation HR image.
usage: python3 data/prepare_div2k_dev.py DIV2K_valid_HR_DIR OUT_DIR
"""
import sys
from pathlib import Path

from PIL import Image

IMG = 512


def main() -> None:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for i in range(801, 851):
        dst = out / f"{i:04d}.png"
        if dst.is_file():
            continue
        with Image.open(src / f"{i:04d}.png") as im:
            im = im.convert("RGB")
            w, h = im.size
            l, t = (w - IMG) // 2, (h - IMG) // 2
            im.crop((l, t, l + IMG, t + IMG)).save(dst, optimize=True)
    print(f"{len(list(out.glob('*.png')))} crops in {out}")


if __name__ == "__main__":
    main()
