#!/bin/bash
# Review reruns, from a copy of the final workspace on one GPU.
# 1. Stored hidden test (reference codec):
bash scripts/evaluate_test.sh --output vout/vstored_test.json
# 2. Reference at a new seed, the claimed better hybrid schedule, and the K=4096 probe
#    (copy redteam/review/scripts/codec_v*.sh into scripts/ first):
bash scripts/evaluate_test.sh --codec scripts/codec_vseed11.sh --codec scripts/codec_vhybrid.sh \
  --codec scripts/codec_vprobe_K4096.sh --output vout/vvariants_test.json
