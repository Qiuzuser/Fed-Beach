#!/usr/bin/env bash
# LLaVA v1.6-Mistral-7B / LLaVA-NeXT: all current VLM tuning families.
set -euo pipefail
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    echo 'Usage: bash run_llava_next_benchmark.sh [GPU_ID] [all|full|full_lora|lora|prompt|adapter|selective|METHOD] [all|0..3] [OPTIONS]'
    echo 'Fixed backbone: LLaVA v1.6-Mistral-7B / LLaVA-NeXT. Defaults: GPU=CUDA_VISIBLE_DEVICES or 0, all methods, all folds.'
    echo 'all: 14 methods x 4 folds = 56 training trials; prompt: 4 methods x 4 folds = 16 trials; fixed LR=1e-4, no default LR search.'
    echo 'Options: --plan_only --seed N --single_lr --output_root DIR --assets DIR --data_root DIR --split_dir DIR'
    echo 'Optional --lr_multipliers enables explicitly requested LR variants; default is 1 only.'
    echo 'Method options: --ditto_lambda 1 --ga_step_size 0.2 --spu_target_fraction 0.0625 --sel_balance 5'
    echo 'Adapter: fedavgadapter_vlm, blend_vlm, mmapp_vlm; MMA++ scales: --mmapp_train_scale 0.01 --mmapp_test_scale 0.005 --mmapp_weight 1'
    echo 'Selective: fedavglast2_vlm (CLIP blocks 21/22 + LLM blocks 30/31 + full Projector), fedspu_vlm, spider_vlm'
    echo 'Prompt: input soft prompts + full Projector; original CLIP and LLM weights remain frozen.'
    echo 'Environment: VLM_PYTHON, VLM_PLAN_ONLY=1, VLM_SAVE_DIR, VLM_ASSETS, VLM_DATA_ROOT, VLM_SPLIT_DIR, VLM_SEED.'
    echo 'One GPU, serial clients; current protocol, automatic compatible resume. Use --plan_only to preview without training.'
    exit 0
fi
VLM_PROJECT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${VLM_PYTHON:-${VLM_PROJECT}/.venv-vlm-unified/bin/python}" "$VLM_PROJECT/tools/vlm/run_vlm_benchmark.py" llava_next "$@"
