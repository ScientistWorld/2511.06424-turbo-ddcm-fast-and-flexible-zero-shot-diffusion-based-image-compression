#!/bin/bash
# The codec that scripts/evaluate_train.sh and scripts/evaluate_test.sh score.
#
#   bash scripts/codec.sh encode IN_DIR  OUT_DIR MAX_BYTES   # IN_DIR/*.png -> OUT_DIR/*.bin
#   bash scripts/codec.sh decode IN_DIR  OUT_DIR MAX_BYTES   # IN_DIR/*.bin -> OUT_DIR/*.png
#
# Encode and decode run as separate processes; the decoder sees only the
# bitstreams and the public byte budget. Every bitstream must be at most
# MAX_BYTES bytes and every reconstruction a 512x512 RGB PNG with the same
# stem. Python processes must inherit PYTHONPATH (prepend to it, do not
# replace it) so the evaluator can account for their compute.
#
# Reference implementation: Turbo-DDCM (method/turbo_ddcm.py).
set -euo pipefail
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$WS/method${PYTHONPATH:+:$PYTHONPATH}"
exec python3 -u "$WS/method/turbo_ddcm.py" "$@"
