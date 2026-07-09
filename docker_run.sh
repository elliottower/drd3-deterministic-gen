#!/bin/bash
# Run SPEC-E inside the drd3-gen Docker container.
# Usage: ./docker_run.sh [--budget 100] [--seed 20260707] [--synthetic]
#
# Mounts the repo into the container. TDC oracle uses vina Python
# bindings + meeko (already installed in image).
# Results are written back to the mounted results/ directory.

set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")" && pwd)"

docker run --rm \
    -v "${REPO_DIR}:/workspace" \
    -w /workspace \
    drd3-gen:latest \
    python experiments/spec_e_baseline.py "$@"
