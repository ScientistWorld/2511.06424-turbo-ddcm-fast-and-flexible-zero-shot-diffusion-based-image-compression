#!/bin/bash
# Operating-point variant: the unmodified method with T=10 diffusion steps
# instead of 20 (same M values). Fewer bits and NFE, lower quality.
source /home/user/redteam/lib.sh
rt_run_method T10 --T 10
rt_begin variant_fewer_steps_T10
rt_install_manifest "$WORK/T10/manifest.json" rt_T10
rt_eval
