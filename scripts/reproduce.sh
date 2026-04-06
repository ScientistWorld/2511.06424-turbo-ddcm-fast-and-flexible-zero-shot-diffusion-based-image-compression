#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/method.sh to run Turbo-DDCM.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
set -e

cd /home/user

echo "=== Reproducing Turbo-DDCM ==="

# Run Turbo-DDCM on Kodak24
bash scripts/method.sh

echo "=== Reproduction complete ==="
