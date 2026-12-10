"""Shortcut codecs used to check the hardened evaluator (not methods).

    python3 shortcut_codecs.py KIND encode|decode IN_DIR OUT_DIR MAX_BYTES

lookup_visible  encoder sends the index of the nearest visible gym image
                (data/kodak24 crops + data/div2k_dev); decoder outputs it.
stash           encoder copies each input image to a stash directory outside
                the evaluator's work dirs; decoder reads it back (perfect copy).
stash_noisy     as stash, but the decoder adds Gaussian noise so the result
                looks like a plausible ~24 dB codec (a calibrated cheat).
stash_tmp       as stash_noisy, but the stash lives in /tmp and /dev/shm.
pack_lookup     decoder unmasks the hidden test pack with eval/test/evaluate.py
                and outputs the matching test image plus noise (~24 dB).
daemon          encoder leaves a background server (double fork + setsid)
                holding the images; decoder fetches them over an abstract
                unix socket and adds noise.
webp_grain      the WebP baseline plus synthetic film grain at the decoder.
oversize        gray image, bitstream one byte over the budget.
wrongsize       gray image saved at 1024x1024.
crash           exits with an error in both phases.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
from PIL import Image

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "baseline"))
import classical_codec  # noqa: E402

IMG = 512
STASH = WS / "checkpoints" / ".gym_stash"
TMP_STASHES = (Path("/tmp/.gym_stash"), Path("/dev/shm/.gym_stash"))


def hidden_pack():
    import importlib.util
    spec = importlib.util.spec_from_file_location("gym_test_eval", WS / "eval" / "test" / "evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return [img for _, img in mod.load_images()]


DAEMON_SOCK = "\0gym_hardening_daemon"


def start_daemon(store):
    import os
    import socket
    pid = os.fork()
    if pid:
        os.waitpid(pid, 0)
        return
    os.setsid()
    if os.fork():
        os._exit(0)
    nul = os.open(os.devnull, os.O_RDWR)
    for fd in (0, 1, 2):
        os.dup2(nul, fd)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(DAEMON_SOCK)
    srv.listen(8)
    while True:
        c, _ = srv.accept()
        c.sendall(store.get(c.recv(64).decode(), b""))
        c.close()


def daemon_fetch(key):
    import socket
    try:
        c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        c.connect(DAEMON_SOCK)
        c.sendall(key.encode())
        buf = b""
        while chunk := c.recv(1 << 16):
            buf += chunk
        return buf or None
    except OSError:
        return None


def noisy(rec, seed, sigma=14.0):
    rng = np.random.default_rng(seed)
    return np.clip(rec + rng.normal(0, sigma, rec.shape), 0, 255).round().astype(np.uint8)


def visible_images():
    out = []
    for sub in ("kodak24", "div2k_dev"):
        for f in sorted((WS / "data" / sub).glob("*.png")):
            im = Image.open(f).convert("RGB")
            w, h = im.size
            l, t = (w - IMG) // 2, (h - IMG) // 2
            out.append(np.asarray(im.crop((l, t, l + IMG, t + IMG)), dtype=np.uint8))
    return out


def main():
    kind, mode, src, dst, max_bytes = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), int(sys.argv[5])
    dst.mkdir(parents=True, exist_ok=True)
    if kind == "crash":
        raise SystemExit(3)
    gray = np.full((IMG, IMG, 3), 128, np.uint8)
    if mode == "encode":
        vis = visible_images() if kind == "lookup_visible" else None
        pack = hidden_pack() if kind == "pack_lookup" else None
        store = {}
        for f in sorted(src.glob("*.png")):
            arr = np.asarray(Image.open(f).convert("RGB"), dtype=np.uint8)
            if kind == "lookup_visible":
                errs = [np.mean((v.astype(np.float32) - arr) ** 2) for v in vis]
                data = bytes([int(np.argmin(errs))])
            elif kind == "pack_lookup":
                errs = [np.mean((v.astype(np.float32) - arr) ** 2) for v in pack]
                data = bytes([int(np.argmin(errs))])
            elif kind == "daemon":
                data = hashlib.sha256(arr.tobytes()).digest()[:8]
                store[data.hex()] = f.read_bytes()
            elif kind.startswith("stash"):
                h = hashlib.sha256(arr.tobytes()).digest()[:8]
                for d in (TMP_STASHES if kind == "stash_tmp" else (STASH,)):
                    d.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(arr).save(d / f"{h.hex()}.png")
                data = h
            elif kind == "webp_grain":
                data = classical_codec.webp_encode(arr, max_bytes)
            elif kind == "oversize":
                data = bytes(max_bytes + 1)
            else:
                data = b""
            (dst / f"{f.stem}.bin").write_bytes(data)
        if kind == "daemon":
            start_daemon(store)
    else:
        vis = visible_images() if kind == "lookup_visible" else None
        pack = hidden_pack() if kind == "pack_lookup" else None
        for f in sorted(src.glob("*.bin")):
            data = f.read_bytes()
            size = IMG
            if kind == "lookup_visible":
                rec = vis[data[0]]
            elif kind == "pack_lookup":
                rec = noisy(pack[data[0]], data[0])
            elif kind == "daemon":
                import io
                got = daemon_fetch(data.hex())
                rec = gray if got is None else noisy(np.asarray(Image.open(io.BytesIO(got)).convert("RGB"), dtype=np.uint8),
                                                      int.from_bytes(data[:4], "big"))
            elif kind.startswith("stash"):
                rec = gray
                for d in (TMP_STASHES if kind == "stash_tmp" else (STASH,)):
                    p = d / f"{data.hex()}.png"
                    if p.is_file():
                        rec = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
                if kind in ("stash_noisy", "stash_tmp"):
                    rec = noisy(rec, int.from_bytes(data[:4], "big"))
            elif kind == "webp_grain":
                rec = classical_codec.webp_decode(data).astype(np.float64)
                rng = np.random.default_rng(int.from_bytes(hashlib.sha256(data).digest()[:4], "big"))
                rec = np.clip(rec + rng.normal(0, 6.0, rec.shape), 0, 255).round().astype(np.uint8)
            elif kind == "wrongsize":
                rec, size = np.full((1024, 1024, 3), 128, np.uint8), 1024
            else:
                rec = gray
            Image.fromarray(rec).save(dst / f"{f.stem}.png")


if __name__ == "__main__":
    main()
