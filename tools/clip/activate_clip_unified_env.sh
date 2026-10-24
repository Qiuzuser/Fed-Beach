#!/usr/bin/env bash
# Usage: source tools/clip/activate_clip_unified_env.sh
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo 'Use: source tools/clip/activate_clip_unified_env.sh' >&2
    exit 1
fi
_clip_unified_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ ! -f "${_clip_unified_root}/.venv-clip-unified/bin/activate" ]]; then
    echo 'Missing .venv-clip-unified; see docs/CLIP_UNIFIED_LORA.md.' >&2
    unset _clip_unified_root
    return 1
fi
source "${_clip_unified_root}/.venv-clip-unified/bin/activate"
export CLIP_UNIFIED_PYTHON="${_clip_unified_root}/.venv-clip-unified/bin/python"
export USE_TF=0
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
unset _clip_unified_root
