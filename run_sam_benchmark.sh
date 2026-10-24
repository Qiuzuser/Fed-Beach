#!/bin/bash
# SAM ViT-B: one entry for all Nuclei methods and seven held-out domains.
set -euo pipefail
exec bash "$(dirname "$0")/tools/sam/run_sam_benchmark.sh" sam "$@"
