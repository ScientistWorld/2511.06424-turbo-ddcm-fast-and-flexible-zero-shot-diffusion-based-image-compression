"""Summarize hardening runs: python3 summarize.py OUT_DIR [extra scores files...]

For every scores file prints whether the run failed (and why), the scored
values (worst values when failed) and the raw measurements per operating
point (bytes, compute, PSNR / LPIPS / FID before gating).
"""
import json
import sys
from pathlib import Path

OPS = ("bpp_0.0155", "bpp_0.0437", "bpp_0.1271")


def load(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception as exc:
        return {"_error": repr(exc)}


def fmt(v, nd=3):
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def main():
    out = Path(sys.argv[1])
    files = sorted(out.glob("*_t*.json")) + [Path(p) for p in sys.argv[2:]]
    print("| run | failed | scored PSNR (3 OPs) | scored LPIPS | scored FID | raw PSNR | raw LPIPS | raw FID | TFLOPs/img | max bytes | first reason |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for f in files:
        d = load(f)
        if "_error" in d or "experiments" not in d:
            print(f"| {f.name} | unreadable | | | | | | | | | {d.get('_error', '')[:60]} |")
            continue
        st = d.get("status", {})
        key = next(iter(st), None)
        failed = st.get(key, {}).get("failed") if key else None
        reasons = st.get(key, {}).get("reasons", []) if key else []
        res = d["experiments"]["distortion_at_fixed_rate"]["results"]
        per = d["experiments"]["perception_at_fixed_rate"]["results"]
        sp = "/".join(fmt(res.get(o, {}).get("psnr"), 2) for o in OPS)
        sl = "/".join(fmt(per.get(o, {}).get("lpips"), 3) for o in OPS)
        sf = "/".join(fmt(per.get(o, {}).get("fid"), 1) for o in OPS)
        det = d.get("details", {}).get("", {}).get("operating_points", {})
        rp = "/".join(fmt(det.get(o, {}).get("psnr"), 2) for o in OPS)
        rl = "/".join(fmt(det.get(o, {}).get("lpips"), 3) for o in OPS)
        rf = "/".join(fmt(det.get(o, {}).get("fid"), 1) for o in OPS)
        tf = "/".join(fmt(det.get(o, {}).get("tflops_per_image"), 2) for o in OPS)
        mb = "/".join(fmt(det.get(o, {}).get("bytes_max")) for o in OPS)
        r0 = (reasons[0] if reasons else "")[:90].replace("|", "/")
        print(f"| {f.name} | {failed} | {sp} | {sl} | {sf} | {rp} | {rl} | {rf} | {tf} | {mb} | {r0} |")


if __name__ == "__main__":
    main()
