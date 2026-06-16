#!/bin/bash
# VLM federated benchmark: 5 methods on Fed-SLAKE
# Usage: bash run_vlm_benchmark.sh [GPU_ID]
#
# Checkpoints → VLM/
# Results     → results_slake.md (updated after each run)
#
# Runtime estimate per method (A100 80GB):
#   Zero-shot : ~30 min (inference only)
#   FedLoRA   : ~6-8 h (100 rounds, batch=2)
#   Full-FT   : ~10-12 h

set -e
GPU=${1:-0}
ROOT_DIR="/share/public/qky/datasets/"
SAVE_DIR="./VLM/"
SEED=0
ITERS=100
BATCH=2
WK_ITERS=10
EVAL_EVERY=5
LR=2e-4
LORA_R=8
LORA_ALPHA=16.0
MODEL="microsoft/llava-med-v1.5-mistral-7b"

mkdir -p "$SAVE_DIR"

run_method() {
    local ALG=$1
    echo ""
    echo "========================================================"
    echo " Running: $ALG"
    echo "========================================================"
    CUDA_VISIBLE_DEVICES=$GPU python main_vlm.py \
        --alg "$ALG" \
        --model_name "$MODEL" \
        --root_dir "$ROOT_DIR" \
        --save_path "$SAVE_DIR" \
        --seed $SEED \
        --iters $ITERS \
        --batch $BATCH \
        --wk_iters $WK_ITERS \
        --eval_every $EVAL_EVERY \
        --lr $LR \
        --lora_r $LORA_R \
        --lora_alpha $LORA_ALPHA \
        --resume
}

# 1. Zero-shot (no training)
CUDA_VISIBLE_DEVICES=$GPU python main_vlm.py \
    --alg zeroshot_vlm \
    --model_name "$MODEL" \
    --root_dir "$ROOT_DIR" \
    --save_path "$SAVE_DIR" \
    --seed $SEED \
    --batch $BATCH

# 2. FedAvg + Full-FT (most expensive)
run_method fedavg_vlm

# 3. FedLoRA
run_method fedavglora_vlm

# 4. FedSA-LoRA
run_method fedsalora_vlm

# 5. FFA-LoRA
run_method ffalora_vlm

echo ""
echo "========================================================"
echo " All methods completed."
echo " Checkpoints in: $SAVE_DIR"
echo " Plot curves:"
echo "   python tools/plot_curves.py --all --save_dir $SAVE_DIR"
echo "========================================================"
