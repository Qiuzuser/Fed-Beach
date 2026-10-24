#!/usr/bin/env bash
# LLaVA v1.6-Mistral-7B / LLaVA-NeXT: all current VLM tuning families.
set -euo pipefail
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    echo 'Usage: bash run_llava_next_benchmark.sh [GPU_ID] [all|full|full_lora|lora|prompt|adapter|selective|METHOD] [all|0..3] [OPTIONS]'
    echo 'Fixed backbone: LLaVA v1.6-Mistral-7B / LLaVA-NeXT. Defaults: GPU=CUDA_VISIBLE_DEVICES or 0, all methods, all folds.'
    echo 'all: 13 methods x 4 folds = 52 experiments; 3 LR candidates each = 156 training trials.'
    echo 'Options: --plan_only --seed N --single_lr --lr_multipliers 0.3 1 3 --output_root DIR --assets DIR --data_root DIR --split_dir DIR'
    echo 'Method options: --ditto_lambda 1 --ga_step_size 0.2 --spu_target_fraction 0.0625 --sel_balance 5'
    echo 'Environment: VLM_PYTHON, VLM_PLAN_ONLY=1, VLM_SAVE_DIR, VLM_ASSETS, VLM_DATA_ROOT, VLM_SPLIT_DIR, VLM_SEED.'
    echo 'One GPU, serial clients; current protocol, automatic compatible resume. Use --plan_only to preview without training.'
    exit 0
fi
VLM_PROJECT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${VLM_PYTHON:-${VLM_PROJECT}/.venv-vlm-unified/bin/python}" "$VLM_PROJECT/tools/vlm/run_vlm_benchmark.py" llava_next "$@"
