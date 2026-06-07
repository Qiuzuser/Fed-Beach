#!/bin/bash
# Run Leave-One-Out experiments for Fed-ISIC2019

# Example usage:
# ./run_leave_one_out.sh fedavglora biomedclip_lora
# ./run_leave_one_out.sh ffalora biomedclip_ffalora
# ./run_leave_one_out.sh lppp biomedclip_lppp

ALG=${1:-fedavglora}
MODEL=${2:-biomedclip_lora}
LR=${3:-1e-3}
ITERS=${4:-300}
SEED=${5:-0}

echo "=========================================="
echo "Fed-ISIC2019 Leave-One-Out Experiment"
echo "=========================================="
echo "Algorithm: $ALG"
echo "Model: $MODEL"
echo "Learning Rate: $LR"
echo "Iterations: $ITERS"
echo "Seed: $SEED"
echo "=========================================="

python3 main_leave_one_out.py \
    --alg $ALG \
    --model $MODEL \
    --dataset fed_isic2019 \
    --root_dir /public/qky/datasets/ \
    --save_path ./cks_isic/ \
    --lr $LR \
    --batch 32 \
    --iters $ITERS \
    --wk_iters 1 \
    --seed $SEED \
    --device cuda

echo ""
echo "Experiment completed!"
echo "Results saved in ./cks_isic/"
