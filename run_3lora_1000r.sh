#!/bin/bash
# Re-run 3 LoRA methods with paper-aligned settings:
#   1000 rounds × 10 local steps (wk_iters=10)
#
# 4 folds parallel per GPU (each ~3GB with batch=16 → 4×3=12GB < 24GB)
# Batch size reduced to 16 to fit 4 parallel per GPU.
#
# Batch 1 (16 experiments simultaneous):
#   GPU 0: FedAvg-LoRA   folds 0,1,2,3
#   GPU 1: FedAvg-LoRA   folds 4,5 + FedSA-LoRA folds 0,1
#   GPU 2: FedSA-LoRA    folds 2,3,4,5
#   GPU 3: FFA-LoRA      folds 0,1,2,3
# Batch 2 (2 experiments):
#   GPU 3: FFA-LoRA      folds 4,5

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

DATASET=fed_isic2019
ROOT_DIR=/public/qky/datasets/
SAVE_PATH=./cks_isic/
LOG_DIR=./logs_isic/
SEED=0
ITERS=1000
WK_ITERS=10

mkdir -p "$LOG_DIR" "$SAVE_PATH"

COMMON="--dataset $DATASET --root_dir $ROOT_DIR --save_path $SAVE_PATH --seed $SEED --device cuda --iters $ITERS --wk_iters $WK_ITERS"

LOCK_DIR="${LOG_DIR}.aggregate_lock_3lora"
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
    local GPU=$1 TAG=$2 ALG=$3 MODEL=$4 UNSEEN=$5
    shift 5
    local LOG="${LOG_DIR}${TAG}_1000r_unseen${UNSEEN}.log"
    local RESULT="${SAVE_PATH}${ALG}_${MODEL}_unseen${UNSEEN}_seed${SEED}_result.txt"

    echo "[$(date '+%F %T')] [GPU $GPU] START  $TAG unseen=$UNSEEN"
    CUDA_VISIBLE_DEVICES=$GPU python3 main_leave_one_out.py $COMMON \
        --alg "$ALG" --model "$MODEL" --unseen_client_id "$UNSEEN" "$@" \
        > "$LOG" 2>&1
    local rc=$?
    if [ $rc -eq 0 ]; then
        echo "[$(date '+%F %T')] [GPU $GPU] DONE   $TAG unseen=$UNSEEN"
    else
        echo "[$(date '+%F %T')] [GPU $GPU] FAIL   $TAG unseen=$UNSEEN (exit=$rc)"
        tail -5 "$LOG" | sed 's/^/    /'
    fi
    refresh_tables
}

echo "================================================================================"
echo "3 LoRA Methods — Paper-aligned: 1000 rounds × 10 wk_iters"
echo "  4 folds parallel per GPU, batch=32"
echo "  BiomedCLIP ViT-B/16  seed=$SEED  GPUs=0,1,2,3"
echo "================================================================================"

refresh_tables

# ─── Batch 1: 16 experiments across 4 GPUs ───
echo "[$(date '+%F %T')] === Batch 1: 16 experiments ==="

# GPU 0: FedAvg-LoRA folds 0,1,2,3
run_one 0 fedavglora fedavglora biomedclip_lora 0 --lr 2e-2 --batch 32 --lora_r 8 --lora_alpha 16.0 &
run_one 0 fedavglora fedavglora biomedclip_lora 1 --lr 2e-2 --batch 32 --lora_r 8 --lora_alpha 16.0 &
run_one 0 fedavglora fedavglora biomedclip_lora 2 --lr 2e-2 --batch 32 --lora_r 8 --lora_alpha 16.0 &
run_one 0 fedavglora fedavglora biomedclip_lora 3 --lr 2e-2 --batch 32 --lora_r 8 --lora_alpha 16.0 &

# GPU 1: FedAvg-LoRA folds 4,5 + FedSA-LoRA folds 0,1
run_one 1 fedavglora fedavglora biomedclip_lora 4 --lr 2e-2 --batch 32 --lora_r 8 --lora_alpha 16.0 &
run_one 1 fedavglora fedavglora biomedclip_lora 5 --lr 2e-2 --batch 32 --lora_r 8 --lora_alpha 16.0 &
run_one 1 fedsalora fedsalora biomedclip_lora 0 --lr 2e-2 --batch 32 --lora_r 8 --lora_alpha 16.0 &
run_one 1 fedsalora fedsalora biomedclip_lora 1 --lr 2e-2 --batch 32 --lora_r 8 --lora_alpha 16.0 &

# GPU 2: FedSA-LoRA folds 2,3,4,5
run_one 2 fedsalora fedsalora biomedclip_lora 2 --lr 2e-2 --batch 32 --lora_r 8 --lora_alpha 16.0 &
run_one 2 fedsalora fedsalora biomedclip_lora 3 --lr 2e-2 --batch 32 --lora_r 8 --lora_alpha 16.0 &
run_one 2 fedsalora fedsalora biomedclip_lora 4 --lr 2e-2 --batch 32 --lora_r 8 --lora_alpha 16.0 &
run_one 2 fedsalora fedsalora biomedclip_lora 5 --lr 2e-2 --batch 32 --lora_r 8 --lora_alpha 16.0 &

# GPU 3: FFA-LoRA folds 0,1,2,3
run_one 3 ffalora ffalora biomedclip_ffalora 0 --lr 2e-1 --batch 32 --lora_r 8 --lora_alpha 8.0 &
run_one 3 ffalora ffalora biomedclip_ffalora 1 --lr 2e-1 --batch 32 --lora_r 8 --lora_alpha 8.0 &
run_one 3 ffalora ffalora biomedclip_ffalora 2 --lr 2e-1 --batch 32 --lora_r 8 --lora_alpha 8.0 &
run_one 3 ffalora ffalora biomedclip_ffalora 3 --lr 2e-1 --batch 32 --lora_r 8 --lora_alpha 8.0 &

wait
echo "[$(date '+%F %T')] === Batch 1 done ==="

# ─── Batch 2: remaining 2 experiments ───
echo "[$(date '+%F %T')] === Batch 2: FFA-LoRA folds 4,5 ==="
run_one 3 ffalora ffalora biomedclip_ffalora 4 --lr 2e-1 --batch 32 --lora_r 8 --lora_alpha 8.0 &
run_one 3 ffalora ffalora biomedclip_ffalora 5 --lr 2e-1 --batch 32 --lora_r 8 --lora_alpha 8.0 &
wait
echo "[$(date '+%F %T')] === Batch 2 done ==="

refresh_tables

echo ""
echo "================================================================================"
echo "All 3 LoRA methods (18 experiments) completed."
echo "================================================================================"
echo ""
echo "=== Final LoRA results ==="
grep -E "LoRA|FFA" ./results_isic.md | grep "|" | grep -v "^#"
