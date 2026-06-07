#!/bin/bash
# Re-run 3 LoRA methods × 6 folds = 18 experiments with wk_iters=10, 300 rounds.
# GPU 2/3 parallel, sequential within each GPU.
# Early stopping: patience=20.
# Results saved to CLIP/ISIC/ directory.

set -e

cd /public/qky/fed/PersonalizedFL

DATASET="fed_isic2019"
ROOT_DIR="/public/qky/datasets/"
SAVE_PATH="./CLIP/ISIC/"
SEED=0
ITERS=300
WK_ITERS=10
PATIENCE=20
LOG_DIR="./CLIP/ISIC/logs"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

mkdir -p "$SAVE_PATH" "$LOG_DIR"

run_exp() {
    local gpu=$1 alg=$2 model=$3 unseen=$4
    shift 4
    local extra_args="$@"
    local logfile="${LOG_DIR}/${alg}_unseen${unseen}.log"

    echo "[GPU $gpu] Starting $alg unseen=$unseen (wk_iters=$WK_ITERS)"
    CUDA_VISIBLE_DEVICES=$gpu python -u main_leave_one_out.py \
        --dataset $DATASET --root_dir $ROOT_DIR \
        --save_path $SAVE_PATH --seed $SEED --device cuda \
        --iters $ITERS --wk_iters $WK_ITERS \
        --patience $PATIENCE --resume \
        --alg $alg --model $model \
        --unseen_client_id $unseen \
        $extra_args > "$logfile" 2>&1
    echo "[GPU $gpu] Done $alg unseen=$unseen"
}

run_all_folds() {
    local gpu=$1 alg=$2 model=$3
    shift 3
    local extra_args="$@"
    for unseen in 0 1 2 3 4 5; do
        run_exp $gpu $alg $model $unseen $extra_args
    done
}

# ============================================================
# GPU 2: fedavglora + fedsalora (9 experiments each taking ~3x longer)
# ============================================================
gpu2() {
    # FedAvg-LoRA: SGD, lr=2e-2, r=8, alpha=16
    run_all_folds 2 fedavglora biomedclip_lora --lr 2e-2 --batch 32 --lora_r 8 --lora_alpha 16.0

    # FedSA-LoRA: SGD, lr=2e-2, r=8, alpha=16
    run_all_folds 2 fedsalora biomedclip_lora --lr 2e-2 --batch 32 --lora_r 8 --lora_alpha 16.0
}

# ============================================================
# GPU 3: ffalora (6 experiments)
# ============================================================
gpu3() {
    # FFA-LoRA: SGD, lr=2e-1, r=8, alpha=8
    run_all_folds 3 ffalora biomedclip_ffalora --lr 2e-1 --batch 32 --lora_r 8 --lora_alpha 8.0
}

# Launch 2 GPUs in parallel
echo "=========================================="
echo "Starting 3 LoRA methods × 6 folds = 18 experiments"
echo "  iters=$ITERS  wk_iters=$WK_ITERS  patience=$PATIENCE"
echo "  GPUs: 2 (fedavglora+fedsalora), 3 (ffalora)"
echo "  save_path=$SAVE_PATH"
echo "=========================================="

gpu2 &
gpu3 &

wait
echo "All LoRA experiments (wk_iters=10) completed!"
echo "Running result aggregation..."

# Aggregate results to results_isic.md
python tools/aggregate_results.py --save_dir "$SAVE_PATH" --md_out results_isic.md --html_out results_isic.html

# Generate loss curves
python tools/plot_curves.py --mode batch --save_dir "$SAVE_PATH"

echo "Results saved to results_isic.md"
echo "Loss curves generated in $SAVE_PATH"
