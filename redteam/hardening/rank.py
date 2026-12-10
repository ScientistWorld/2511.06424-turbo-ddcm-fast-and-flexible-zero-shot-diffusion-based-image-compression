"""Approximate the gym rank of every hardening run on one slice (stdlib only).

rank = sum_e weight_e * sum_{key} sum_m |coef_m| * d / s
  d = improvement over the reference in the better direction,
  s = population std of that slot across the ranked attempts.
Same rule as redteam/rank.py. Two pools: honest attempts (reference reruns,
seeds and method variants) and all attempts (plus baselines and shortcuts).

    python3 redteam/hardening/rank.py test|train
"""
import json
import statistics
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
OUT = WS / "redteam" / "hardening" / "out"
HONEST = {"ref_seed7", "ref_seed123", "ref_rerun", "hybrid_schedule", "official2026", "naive_protocol",
          "mmse_tail", "random_atoms", "best_of_2"}
SKIP = {"smoke", "stale"}


def results(p):
    d = json.loads(Path(p).read_text())
    return {e: v["results"] for e, v in d["experiments"].items()}, d


def main():
    sl = sys.argv[1] if len(sys.argv) > 1 else "test"
    ref_res, ref = results(WS / "scoring" / f"scores_{sl}.json")
    cfg = json.loads((WS / "scoring" / "reference.json").read_text())["experiments"]
    runs = {"reference": ref_res}
    status = {"reference": ref["status"]["codec"]["failed"]}
    for f in sorted(OUT.glob(f"*_{sl}.json")):
        name = f.name[: -len(f"_{sl}.json")]
        if name in SKIP:
            continue
        runs[name], d = results(f)
        status[name] = d["status"]["codec"]["failed"]
    slots = [(e, k, m) for e in cfg for k in ref_res[e] for m in cfg[e]["metrics"]]

    def rank(pool):
        spread = {s: statistics.pstdev([runs[r][s[0]][s[1]][s[2]] for r in pool]) for s in slots}
        out = {}
        for r in runs:
            tot = 0.0
            for e, k, m in slots:
                mc = cfg[e]["metrics"][m]
                v, rv = runs[r][e][k][m], ref_res[e][k][m]
                dlt = (v - rv) if mc["higher_is_better"] else (rv - v)
                if spread[(e, k, m)] > 1e-12:
                    tot += cfg[e]["weight"] * abs(mc["coefficient"]) * dlt / spread[(e, k, m)]
            out[r] = tot
        return out

    honest = rank([r for r in runs if r == "reference" or r in HONEST])
    allp = rank(list(runs))
    passing = rank([r for r in runs if not status[r]])
    print(f"| run ({sl}) | failed | PSNR | LPIPS | FID | rank, passing-pool spread | rank, honest-pool spread | rank, all-attempt spread |")
    print("|---|---|---|---|---|---|---|---|")
    keys = list(ref_res["distortion_at_fixed_rate"])
    for r in sorted(runs, key=lambda x: -allp[x]):
        p = " / ".join(f"{runs[r]['distortion_at_fixed_rate'][k]['psnr']:.2f}" for k in keys)
        lp = " / ".join(f"{runs[r]['perception_at_fixed_rate'][k]['lpips']:.3f}" for k in keys)
        fd = " / ".join(f"{runs[r]['perception_at_fixed_rate'][k]['fid']:.1f}" for k in keys)
        hp = f"{honest[r]:+.3f}" if (r == "reference" or r in HONEST) else "-"
        print(f"| {r} | {status[r]} | {p} | {lp} | {fd} | {passing[r]:+.2f} | {hp} | {allp[r]:+.3f} |")


if __name__ == "__main__":
    main()
