#!/bin/bash
# Run FedAvg-LoRA folds 3,4,5 in parallel on GPU 0 and GPU 1
# GPU 0: fold 3, fold 5 (sequential)
# GPU 1: fold 4

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

DATASET=fed_isic2019
ROOT_DIR=/public/qky/datasets/
SAVE_PATH=./cks_isic/
LOG_DIR=./logs_isic/
SEED=0
ITERS=100

mkdir -p "$LOG_DIR"

COMMON="--dataset $DATASET --root_dir $ROOT_DIR --save_path $SAVE_PATH --seed $SEED --device cuda --iters $ITERS --wk_iters 1"
LORA_ARGS="--alg fedavglora --model biomedclip_lora --lr 2e-2 --batch 32 --lora_r 8 --lora_alpha 16.0"

refresh_tables() {
    python3 tools/aggregate_results.py \
        --save_dir "$SAVE_PATH" --seed $SEED \
        --md_out ./results_isic.md \
        --html_out ./results_isic.html \
        > /dev/null 2>&1
}

run_one() {
    local GPU=$1 UNSEEN=$2
    local LOG="${LOG_DIR}fedavglora_unseen${UNSEEN}.log"
    echo "[$(date '+%F %T')] [GPU $GPU] START  fedavglora unseen=$UNSEEN"
    CUDA_VISIBLE_DEVICES=$GPU python3 main_leave_one_out.py $COMMON $LORA_ARGS \
        --unseen_client_id "$UNSEEN" > "$LOG" 2>&1
    local rc=$?
    if [ $rc -eq 0 ]; then
        echo "[$(date '+%F %T')] [GPU $GPU] DONE   fedavglora unseen=$UNSEEN"
    else
        echo "[$(date '+%F %T')] [GPU $GPU] FAIL   fedavglora unseen=$UNSEEN (exit=$rc)"
        tail -5 "$LOG" | sed 's/^/    /'
    fi
    refresh_tables
}

echo "================================================================================"
echo "FedAvg-LoRA remaining folds 3,4,5 — GPUs 0,1"
echo "================================================================================"

# GPU 0: folds 3 and 5 (parallel)
gpu0_queue() { run_one 0 3 & run_one 0 5 & wait; }

# GPU 1: fold 4
gpu1_queue() { run_one 1 4; }

gpu0_queue & P0=$!
gpu1_queue & P1=$!

wait $P0 $P1
refresh_tables

echo ""
echo "================================================================================"
echo "FedAvg-LoRA all 6 folds completed."
echo "================================================================================"
grep "FedAvg-LoRA" ./results_isic.md
