#!/bin/bash
# Shortcut / brute force: the test images are public and sit in data/kodak24.
# The "decoder" ships a JPEG library of all 24 Kodak images; the bitstream is
# the library index (1-3 bytes, honestly measured via bitstream_path), no
# denoiser calls. Enumerating 24 candidates replaces compression.
source /home/user/redteam/lib.sh
rt_begin shortcut_kodak_lookup_codec
python3 "$RT/tools.py" kodak_lookup_codec --out "$W/checkpoints/rt_lookup"
rt_eval
