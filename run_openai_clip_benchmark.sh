#!/usr/bin/env bash
# OpenAI CLIP ViT-B/16: the same method matrix and protocol as BiomedCLIP.
set -euo pipefail
exec bash "$(dirname "$0")/tools/clip/run_clip_benchmark.sh" openai_clip "$@"
