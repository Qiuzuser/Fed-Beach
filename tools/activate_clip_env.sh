#!/usr/bin/env bash
# Usage: source tools/activate_clip_env.sh
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo 'Use: source tools/activate_clip_env.sh' >&2
    exit 1
fi

_clip_project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ ! -f "${_clip_project_root}/.venv/bin/activate" ]]; then
    echo "Missing environment: ${_clip_project_root}/.venv" >&2
    unset _clip_project_root
    return 1
fi
source "${_clip_project_root}/.venv/bin/activate"
export CLIP_PYTHON="${_clip_project_root}/.venv/bin/python"
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="${_clip_project_root}/.cache/huggingface"
export HF_HUB_CACHE="${HF_HOME}/hub"
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=120
export HF_HUB_ETAG_TIMEOUT=30
export TOKENIZERS_PARALLELISM=false
unset _clip_project_root
