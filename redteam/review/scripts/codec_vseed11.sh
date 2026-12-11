#!/bin/bash
# review rerun: the reference codec at a new seed
export TURBO_DDCM_SEED=11
exec bash /home/user/scripts/codec.sh "$@"
