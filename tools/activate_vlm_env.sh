#!/usr/bin/env bash
# Usage: source tools/activate_vlm_env.sh
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo 'Use: source tools/activate_vlm_env.sh' >&2
    exit 1
fi

_vlm_project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
_vlm_workspace="$(cd -- "${_vlm_project_root}/../.." && pwd)"
export VLM_ENV_DIR="${VLM_ENV_DIR:-${_vlm_workspace}/envs/vlm}"
if [[ ! -x "${VLM_ENV_DIR}/bin/python" ]]; then
    echo "Missing VLM environment: ${VLM_ENV_DIR}" >&2
    unset _vlm_project_root _vlm_workspace
    return 1
fi
if ! command -v conda >/dev/null 2>&1; then
    echo 'Conda is required to activate the VLM environment.' >&2
    unset _vlm_project_root _vlm_workspace
    return 1
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${VLM_ENV_DIR}" || return 1
export VLM_PYTHON="${VLM_ENV_DIR}/bin/python"
# LLaVA-Med pins bitsandbytes 0.41.0, whose newest binary is CUDA 12.2.
# Load that CUDA-12-compatible binary alongside PyTorch's CUDA 12.4 runtime.
export BNB_CUDA_VERSION="${BNB_CUDA_VERSION:-122}"
export VLM_MODEL="${VLM_MODEL:-${_vlm_workspace}/models/llava-med-v1.5-mistral-7b}"
export VLM_CLIP_MODEL="${VLM_CLIP_MODEL:-${_vlm_workspace}/models/clip-vit-large-patch14-336}"
export VLM_DATA_ROOT="${VLM_DATA_ROOT:-${_vlm_workspace}/database}"
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="${_vlm_workspace}/.cache/huggingface"
export HF_HUB_CACHE="${HF_HOME}/hub"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=120
export HF_HUB_ETAG_TIMEOUT=30
export TOKENIZERS_PARALLELISM=false
unset _vlm_project_root _vlm_workspace
