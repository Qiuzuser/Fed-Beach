#!/usr/bin/env bash
# BiomedCLIP: all current ISIC methods and six held-out clients.
set -euo pipefail
exec bash "$(dirname "$0")/tools/clip/run_clip_benchmark.sh" biomedclip "$@"
