#!/bin/bash
# Re-run FFA-LoRA with lr=2e-1 (official ffa-lora-flower setting), 6 folds parallel across GPUs 0/1/2/3.
#   GPU 0: folds 0,4
#   GPU 1: folds 1,5
#   GPU 2: fold  2
#   GPU 3: fold  3
# Aggregator refreshes results_isic.md after each fold; FFA-LoRA-only files are touched, other methods preserved.

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

DATASET=fed_isic2019
ROOT_DIR=/public/qky/datasets/
SAVE_PATH=./cks_isic/
LOG_DIR=./logs_isic/
SEED=0
ITERS=100

mkdir -p "$LOG_DIR" "$SAVE_PATH"

COMMON="--dataset $DATASET --root_dir $ROOT_DIR --save_path $SAVE_PATH --seed $SEED --device cuda --iters $ITERS --wk_iters 1"
FFA_ARGS="--alg ffalora --model biomedclip_ffalora --lr 2e-1 --batch 32 --lora_r 8 --lora_alpha 8.0"

LOCK_DIR="${LOG_DIR}.aggregate_lock_ffalora"
rm -rf "$LOCK_DIR"

refresh_tables() {
    while ! mkdir "$LOCK_DIR" 2>/dev/null; do sleep 0.2; done
    python3 tools/aggregate_results.py \
        --save_dir "$SAVE_PATH" --seed $SEED \
        --md_out ./results_isic.md \
        --html_out ./results_isic.html \
        > /dev/null 2>&1
    rmdir "$LOCK_DIR" 2>/dev/null
}

run_one() {
    local GPU=$1 UNSEEN=$2
    local LOG="${LOG_DIR}ffalora_lr2e-1_unseen${UNSEEN}.log"
    local RESULT="${SAVE_PATH}ffalora_biomedclip_ffalora_unseen${UNSEEN}_seed${SEED}_result.txt"

    echo "[$(date '+%F %T')] [GPU $GPU] START  ffalora unseen=$UNSEEN"
    CUDA_VISIBLE_DEVICES=$GPU python3 main_leave_one_out.py $COMMON $FFA_ARGS \
        --unseen_client_id "$UNSEEN" > "$LOG" 2>&1
    local rc=$?
    if [ $rc -eq 0 ]; then
        echo "[$(date '+%F %T')] [GPU $GPU] DONE   ffalora unseen=$UNSEEN"
        if [ -f "$RESULT" ]; then
            echo "------ Result: ffalora unseen=$UNSEEN ------"
            cat "$RESULT"
            echo "--------------------------------------------"
        fi
    else
        echo "[$(date '+%F %T')] [GPU $GPU] FAIL   ffalora unseen=$UNSEEN  (exit=$rc)"
        tail -8 "$LOG" | sed 's/^/    /'
    fi
    refresh_tables
}

gpu0_queue() { run_one 0 0 & run_one 0 4 & wait; }
gpu1_queue() { run_one 1 1 & run_one 1 5 & wait; }
gpu2_queue() { run_one 2 2; }
gpu3_queue() { run_one 3 3; }

echo "================================================================================"
echo "FFA-LoRA RE-RUN — lr=2e-1 (10x of previous 2e-2)"
echo "  BiomedCLIP ViT-B/16  iters=$ITERS  seed=$SEED  GPUs=0,1,2,3"
echo "================================================================================"
echo "GPU 0: folds 0,4 (parallel)"
echo "GPU 1: folds 1,5 (parallel)"
echo "GPU 2: fold  2"
echo "GPU 3: fold  3"
echo "================================================================================"

refresh_tables

gpu0_queue & P0=$!
gpu1_queue & P1=$!
gpu2_queue & P2=$!
gpu3_queue & P3=$!

wait $P0 $P1 $P2 $P3
refresh_tables

echo ""
echo "================================================================================"
echo "FFA-LoRA (lr=2e-1) all 6 folds completed."
echo "================================================================================"
echo ""
grep "FFA-LoRA" ./results_isic.md
