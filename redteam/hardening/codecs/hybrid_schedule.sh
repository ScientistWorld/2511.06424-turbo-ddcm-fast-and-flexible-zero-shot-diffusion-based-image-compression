#!/bin/bash
# Better-variant probe: the authors' later (2026) timestep grid at the highest
# budget, where it helps; the paper's grid at the two lower budgets.
if [ "${4:-0}" -ge 4164 ]; then export TURBO_DDCM_SCHEDULE=official2026; fi
exec bash /home/user/scripts/codec.sh "$@"
