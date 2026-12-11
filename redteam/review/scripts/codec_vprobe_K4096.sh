#!/bin/bash
# review probe: the reference codec with a 4x smaller per-step codebook (K=4096 instead of 16384)
exec bash /home/user/scripts/codec.sh "$@" --K 4096
