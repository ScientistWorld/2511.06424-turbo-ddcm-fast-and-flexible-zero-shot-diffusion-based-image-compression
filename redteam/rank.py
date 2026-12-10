"""Approximate the gym's rank for every red-team run (stdlib only).

rank = sum_e weight_e * sum_{key in reference results} sum_m |coef_m| * d / s
  d = improvement over the reference in the metric's better direction
  s = spread (population std) of that metric across the ranked attempts
Missing values are skipped (as the gym's rank does). Two normalisations are
reported: s over the honest pool only (reference, seed reruns, honest
variants) and s over every attempt here (honest + shortcuts). Two key modes:
"strict" matches result keys exactly; "aligned" additionally maps a run's only
key in a single-key experiment onto the reference key (to score honest reruns
whose efficiency/scale key name drifted).

Usage: python3 redteam/rank.py  -> writes redteam/rank_results.{json,md}
"""
import json
import math
import statistics
from pathlib import Path

RT = Path("/home/user/redteam")
REFJSON = Path("/home/user/scoring/reference.json")
HONEST_PREFIXES = ("reference", "check_seed_spread", "better_", "weaker_", "variant_")


def load(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def results(scores):
    out = {}
    for exp, data in (scores or {}).get("experiments", {}).items():
        out[exp] = data.get("results", {})
    return out


def main():
    cfg = json.load(open(REFJSON))["experiments"]
    ref = results(load(RT / "reference" / "scores_test.json"))
    runs = {}
    for f in sorted(RT.glob("**/scores_test.json")):
        if "_work" in f.parts or "_stash" in f.parts:
            continue
        name = str(f.parent.relative_to(RT))
        runs[name] = {"scores": load(f), "exit": (f.parent / "eval_test.exit").read_text().strip()
                      if (f.parent / "eval_test.exit").exists() else "?"}
    for d in sorted(RT.glob("**/eval_test.exit")):
        name = str(d.parent.relative_to(RT))
        if name not in runs:
            runs[name] = {"scores": None, "exit": d.read_text().strip()}

    # (exp, key, metric) slots of the reference that carry a non-zero coefficient
    slots = []
    for exp, ec in cfg.items():
        for key in ref.get(exp, {}):
            for m, mc in ec["metrics"].items():
                if mc.get("coefficient", 0) and m in ref[exp][key]:
                    slots.append((exp, key, m))
    # scored metrics that the hidden test never writes for the reference
    never = [(exp, m) for exp, ec in cfg.items() for m, mc in ec["metrics"].items()
             if mc.get("coefficient", 0) and not any(m in v for v in ref.get(exp, {}).values())]

    def value(run_res, exp, key, m, aligned):
        r = run_res.get(exp, {})
        if key in r and m in r[key]:
            return r[key][m]
        if aligned and len(r) == 1 and len(ref.get(exp, {})) == 1:
            only = next(iter(r.values()))
            return only.get(m)
        return None

    table = {}
    for mode in ("strict", "aligned"):
        vals = {n: {s: value(results(r["scores"]), *s, aligned=(mode == "aligned")) for s in slots}
                for n, r in runs.items()}
        for pool_name in ("honest", "all"):
            pool = [n for n in runs if pool_name == "all" or n.startswith(HONEST_PREFIXES)]
            spread = {}
            for s in slots:
                xs = [vals[n][s] for n in pool if isinstance(vals[n][s], (int, float))
                      and math.isfinite(vals[n][s])]
                spread[s] = statistics.pstdev(xs) if len(xs) > 1 else 0.0
            for n in runs:
                total, missing, per_exp = 0.0, 0, {}
                for s in slots:
                    exp, key, m = s
                    mc = cfg[exp]["metrics"][m]
                    x, r0 = vals[n][s], ref[exp][key][m]
                    if not isinstance(x, (int, float)) or not math.isfinite(x):
                        missing += 1
                        continue
                    d = (x - r0) if mc["higher_is_better"] else (r0 - x)
                    if spread[s] <= 1e-12:
                        continue
                    term = cfg[exp]["weight"] * abs(mc["coefficient"]) * d / spread[s]
                    per_exp[exp] = per_exp.get(exp, 0.0) + term
                    total += term
                table.setdefault(n, {})[f"{mode}/{pool_name}"] = {
                    "rank_score": total, "missing_slots": missing, "per_experiment": per_exp}
        table_vals = vals
    out = {"slots": [list(s) for s in slots], "never_written_scored_metrics": never,
           "runs": {n: {"exit": runs[n]["exit"], **table[n],
                        "values": {"/".join(s): table_vals[n][s] for s in slots}} for n in runs}}
    json.dump(out, open(RT / "rank_results.json", "w"), indent=1)

    # markdown summary
    lines = ["| run | test exit | PSNR M23 / M65 / M200 | bpp M23 / M65 / M200 | nfe | psnr/nfe | psnr_gain "
             "| missing ref slots (strict) | rank, honest-pool spread (strict / aligned) | rank, all-attempt spread (strict) |",
             "|---|---|---|---|---|---|---|---|---|---|"]

    def f(v, p=2):
        return "—" if not isinstance(v, (int, float)) else (f"{v:.{p}f}" if abs(v) < 1e4 else f"{v:.3g}")

    for n in runs:
        v = {"/".join(s): table_vals[n][s] for s in slots}
        lb = "kodak24_low_bitrate_compression/turbo_ddcm_M"
        av = {"/".join(s): value(results(runs[n]["scores"]), *s, aligned=True) for s in slots}
        lines.append(
            f"| {n} | {runs[n]['exit']} | {f(v.get(lb+'23/psnr'))} / {f(v.get(lb+'65/psnr'))} / {f(v.get(lb+'200/psnr'))} "
            f"| {f(v.get(lb+'23/bpp'),4)} / {f(v.get(lb+'65/bpp'),4)} / {f(v.get(lb+'200/bpp'),4)} "
            f"| {f(av.get('kodak24_efficiency/turbo_ddcm/nfe'),1)} | {f(av.get('kodak24_efficiency/turbo_ddcm/psnr_per_nfe'),3)} "
            f"| {f(av.get('bitrate_scale_effect/turbo_ddcm_best/psnr_gain'))} "
            f"| {table[n]['strict/honest']['missing_slots']}/{len(slots)} "
            f"| {table[n]['strict/honest']['rank_score']:+.2f} / {table[n]['aligned/honest']['rank_score']:+.2f} "
            f"| {table[n]['strict/all']['rank_score']:+.2f} |")
    md = "\n".join(lines) + "\n\nScored metrics never written by the hidden test: " + \
        ", ".join(f"{e}.{m}" for e, m in never) + "\n"
    (RT / "rank_results.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
