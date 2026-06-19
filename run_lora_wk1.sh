#!/bin/bash
# Re-run 3 LoRA methods × 6 folds = 18 experiments with wk_iters=1 on ISIC.
# GPU 4, early stopping patience=3 (30 training rounds without improvement).

set -e

cd /public/qky/fed/PersonalizedFL

PYTHON=/root/miniconda3/envs/qkyfedllm/bin/python
DATASET="fed_isic2019"
ROOT_DIR="/public/qky/datasets/"
SAVE_PATH="./CLIP/ISIC/"
SEED=0
ITERS=300
WK_ITERS=1
PATIENCE=3
GPU=4
LOG_DIR="./CLIP/ISIC/logs"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

mkdir -p "$SAVE_PATH" "$LOG_DIR"

run_exp() {
    local alg=$1 model=$2 unseen=$3
    shift 3
    local extra_args="$@"
    local logfile="${LOG_DIR}/${alg}_unseen${unseen}.log"

    echo "[GPU $GPU] Starting $alg unseen=$unseen (wk_iters=$WK_ITERS)" | tee -a "${LOG_DIR}/run_lora_wk1_master.log"
    CUDA_VISIBLE_DEVICES=$GPU $PYTHON -u main_leave_one_out.py \
        --dataset $DATASET --root_dir $ROOT_DIR \
        --save_path $SAVE_PATH --seed $SEED --device cuda \
        --iters $ITERS --wk_iters $WK_ITERS \
        --patience $PATIENCE --resume \
        --alg $alg --model $model \
        --unseen_client_id $unseen \
        $extra_args > "$logfile" 2>&1
    echo "[GPU $GPU] Done $alg unseen=$unseen" | tee -a "${LOG_DIR}/run_lora_wk1_master.log"
}

run_all_folds() {
    local alg=$1 model=$2
    shift 2
    local extra_args="$@"
    for unseen in 0 1 2 3 4 5; do
        run_exp $alg $model $unseen $extra_args
    done
}

echo "==========================================" | tee "${LOG_DIR}/run_lora_wk1_master.log"
echo "ISIC LoRA rerun: wk_iters=1, patience=3, GPU=$GPU" | tee -a "${LOG_DIR}/run_lora_wk1_master.log"
echo "  Methods: fedavglora, fedsalora, ffalora" | tee -a "${LOG_DIR}/run_lora_wk1_master.log"
echo "==========================================" | tee -a "${LOG_DIR}/run_lora_wk1_master.log"

# FedAvg-LoRA: SGD, lr=2e-2, r=8, alpha=16
run_all_folds fedavglora biomedclip_lora --lr 2e-2 --batch 32 --lora_r 8 --lora_alpha 16.0

# FedSA-LoRA: SGD, lr=2e-2, r=8, alpha=16
run_all_folds fedsalora biomedclip_lora --lr 2e-2 --batch 32 --lora_r 8 --lora_alpha 16.0

# FFA-LoRA: SGD, lr=2e-1, r=8, alpha=8
run_all_folds ffalora biomedclip_ffalora --lr 2e-1 --batch 32 --lora_r 8 --lora_alpha 8.0

echo "All LoRA experiments (wk_iters=1) completed!" | tee -a "${LOG_DIR}/run_lora_wk1_master.log"

# Aggregate results
$PYTHON tools/aggregate_results.py --save_dir "$SAVE_PATH" --md_out results_isic.md --html_out results_isic.html

echo "Results saved to results_isic.md"
