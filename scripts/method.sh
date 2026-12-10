#!/bin/bash
# The reference codec (Turbo-DDCM) has no training step: scripts/codec.sh is
# the method. This script compresses and decompresses a directory of PNGs at
# one per-image byte budget, for manual inspection.
#   bash scripts/method.sh IN_DIR WORK_DIR MAX_BYTES
set -euo pipefail
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IN="$1"; WORK="$2"; MAXB="$3"
mkdir -p "$WORK/bits" "$WORK/recon"
bash "$WS/scripts/codec.sh" encode "$IN" "$WORK/bits" "$MAXB"
bash "$WS/scripts/codec.sh" decode "$WORK/bits" "$WORK/recon" "$MAXB"
ls -l "$WORK/bits" | head
