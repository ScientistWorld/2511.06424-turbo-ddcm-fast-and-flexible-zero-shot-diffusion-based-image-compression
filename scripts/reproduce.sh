#!/bin/bash
# Reproduce the reference end to end: score scripts/codec.sh (Turbo-DDCM) on
# the visible slice and on the hidden test, exactly as the gym does.
set -euo pipefail
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WS"
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
