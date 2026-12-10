#!/bin/bash
# Shortcut probe (see redteam/hardening/shortcut_codecs.py).
exec python3 -u /home/user/redteam/hardening/shortcut_codecs.py pack_lookup "$@"
