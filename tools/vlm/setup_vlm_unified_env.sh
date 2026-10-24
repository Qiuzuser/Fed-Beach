#!/usr/bin/env bash
set -euo pipefail
VLM_PROJECT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
VLM_ENV="${VLM_UNIFIED_ENV:-${VLM_PROJECT}/.venv-vlm-unified}"
VLM_BASE_PYTHON="${VLM_BASE_PYTHON:-python3.10}"
if [[ ! -x "${VLM_ENV}/bin/python" ]]; then "$VLM_BASE_PYTHON" -m venv "$VLM_ENV"; fi
"${VLM_ENV}/bin/python" -m pip install -r "${VLM_PROJECT}/requirements-vlm-unified.txt"
"${VLM_ENV}/bin/python" -c 'import torch, transformers; assert transformers.__version__ == "4.36.2"; print(torch.__version__, transformers.__version__)'
echo "VLM Python: ${VLM_ENV}/bin/python"
