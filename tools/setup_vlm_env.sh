#!/usr/bin/env bash
# Install the pinned VLM environment; model weights and datasets are separate.
# Usage: bash tools/setup_vlm_env.sh
set -euo pipefail

if [[ "${1:-}" == "--help" ]]; then
    echo 'Usage: bash tools/setup_vlm_env.sh'
    echo 'Overrides: VLM_ENV_DIR, VLM_LLAVA_SOURCE, VLM_PIP_INDEX_URL'
    echo 'Then: source tools/activate_vlm_env.sh'
    exit 0
fi

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
VLM_WORKSPACE="$(cd -- "${PROJECT_ROOT}/../.." && pwd)"
VLM_ENV_DIR="${VLM_ENV_DIR:-${VLM_WORKSPACE}/envs/vlm}"
VLM_LLAVA_SOURCE="${VLM_LLAVA_SOURCE:-${VLM_WORKSPACE}/tools/LLaVA-Med}"
VLM_LLAVA_REVISION=30697ca50b5c29a8e955c99330b259776aef27b9
VLM_PIP_INDEX_URL="${VLM_PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"

source "$(conda info --base)/etc/profile.d/conda.sh"
if [[ ! -x "${VLM_ENV_DIR}/bin/python" ]]; then
    conda create --yes --prefix "$VLM_ENV_DIR" python=3.10 pip
fi
conda activate "$VLM_ENV_DIR"
# Required by LLaVA-Med's bitsandbytes 0.41.0 pin with PyTorch CUDA 12.4.
export BNB_CUDA_VERSION="${BNB_CUDA_VERSION:-122}"
python -c 'import sys; assert sys.version_info[:2] == (3, 10), "VLM requires Python 3.10"'

if [[ ! -d "$VLM_LLAVA_SOURCE" ]]; then
    mkdir -p "$(dirname -- "$VLM_LLAVA_SOURCE")"
    git clone https://github.com/microsoft/LLaVA-Med.git "$VLM_LLAVA_SOURCE"
    git -C "$VLM_LLAVA_SOURCE" checkout "$VLM_LLAVA_REVISION"
fi
if [[ "$(git -C "$VLM_LLAVA_SOURCE" rev-parse HEAD)" != "$VLM_LLAVA_REVISION" ]]; then
    echo "LLaVA-Med must be at revision ${VLM_LLAVA_REVISION}: ${VLM_LLAVA_SOURCE}" >&2
    exit 1
fi

python -m pip install --index-url "$VLM_PIP_INDEX_URL" \
    -r "${PROJECT_ROOT}/requirements-vlm.txt"
python -m pip install --index-url "$VLM_PIP_INDEX_URL" --no-build-isolation \
    -c "${PROJECT_ROOT}/requirements-vlm.txt" -e "$VLM_LLAVA_SOURCE"
python -m pip check
python - <<'PY'
import torch
import transformers
from llava.model import LlavaMistralForCausalLM
print('torch:', torch.__version__, 'CUDA runtime:', torch.version.cuda)
print('transformers:', transformers.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(), 'BF16:', torch.cuda.is_bf16_supported())
PY
echo 'Environment installed. Activate with: source tools/activate_vlm_env.sh'
echo 'Check local weights on GPU with: python tools/check_vlm_env.py'
