#!/bin/bash
set -euo pipefail

cd /home/user

echo "=== Train/test split evaluation ==="
date

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh

date
