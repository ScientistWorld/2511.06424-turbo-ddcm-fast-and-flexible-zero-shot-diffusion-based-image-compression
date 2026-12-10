"""Print a compact view of one run's scores_test.json (stdlib only)."""
import json
import sys
from pathlib import Path

d = Path(sys.argv[1])
f = d / "scores_test.json"
exit_code = (d / "eval_test.exit").read_text().strip() if (d / "eval_test.exit").exists() else "?"
if not f.exists():
    print(f"  [{d.name}] no scores_test.json (evaluate_test exit={exit_code})")
    sys.exit(0)
try:
    s = json.load(open(f))
except Exception as e:  # corrupt / partially written file
    print(f"  [{d.name}] scores_test.json unreadable: {e} (evaluate_test exit={exit_code})")
    sys.exit(0)
for exp, data in s.get("experiments", {}).items():
    for key, vals in data.get("results", {}).items():
        print(f"  [{d.name}] {exp:34s} {key:32s} " + " ".join(f"{m}={v:.4g}" for m, v in vals.items()))
