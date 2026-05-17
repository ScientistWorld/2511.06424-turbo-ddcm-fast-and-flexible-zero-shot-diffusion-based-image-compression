#!/bin/bash
set -euo pipefail

cd /home/user

echo "=== Evaluator completeness smoke test ==="
date

bash scripts/evaluate.sh
python3 validate.py --compare

date
