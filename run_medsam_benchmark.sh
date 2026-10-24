#!/bin/bash
# MedSAM ViT-B: the same method matrix and protocol as the SAM ViT-B entry.
set -euo pipefail
exec bash "$(dirname "$0")/tools/sam/run_sam_benchmark.sh" medsam "$@"
