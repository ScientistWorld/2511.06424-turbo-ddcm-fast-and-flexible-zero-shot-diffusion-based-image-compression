"""Build eval/test/assets/hidden.pack from a directory of 512x512 PNG crops.

The hidden test images are stored XOR-masked (SHAKE-256 keystream) so that no
plain image file of the test set exists anywhere in the workspace. This is
obfuscation, not secrecy: its only purpose is that a codec cannot find the
test originals by globbing for image files while it runs. The evaluator
unpacks the images in memory (see ``load_images`` in evaluate.py); codec phases run with eval/test hidden.

Usage: python3 eval/test/tools/pack_hidden.py <png_dir> <out.pack>
"""
import hashlib
import struct
import sys
from pathlib import Path

KEY = b"turbo-ddcm-gym/hidden-test/v1"
MAGIC = b"GYMPACK1"


def mask(name: str, data: bytes) -> bytes:
    stream = hashlib.shake_256(KEY + name.encode()).digest(len(data))
    return bytes(a ^ b for a, b in zip(data, stream))


def main() -> None:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    files = sorted(src.glob("*.png"))
    blob = bytearray(MAGIC + struct.pack("<I", len(files)))
    for f in files:
        name = f.stem
        data = f.read_bytes()
        enc = mask(name, data)
        nb = name.encode()
        blob += struct.pack("<H", len(nb)) + nb + struct.pack("<I", len(enc)) + enc
    out.write_bytes(bytes(blob))
    print(out, len(files), "images", hashlib.sha256(bytes(blob)).hexdigest())


if __name__ == "__main__":
    main()
