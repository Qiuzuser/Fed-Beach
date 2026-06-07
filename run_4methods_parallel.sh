#!/bin/bash
# Run 4 methods with INTRA-GPU PARALLELISM for maximum speed.
#   GPU 0: FedAvg-LoRA  (6 folds, 3 parallel at a time ~ 3×5.8GB = 17.4GB < 24.5GB)
#   GPU 1: FFA-LoRA     (6 folds, 3 parallel at a time)
#   GPU 2: LP++         (6 folds, ALL 6 parallel ~ 6×3.4GB = 20.4GB < 24.5GB)
#   GPU 3: BitFit       (6 folds, 3 parallel at a time)
#
# Master log: logs_isic/_master_4methods.log
# Usage: nohup bash run_4methods_parallel.sh > ./logs_isic/_master_4methods.log 2>&1 &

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

LOCK_DIR="${LOG_DIR}.aggregate_lock_4m"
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
    local LOG="${LOG_DIR}${TAG}_unseen${UNSEEN}.log"
    local RESULT="${SAVE_PATH}${ALG}_${MODEL}_unseen${UNSEEN}_seed${SEED}_result.txt"

    echo "[$(date '+%F %T')] [GPU $GPU] START  $TAG unseen=$UNSEEN"

    CUDA_VISIBLE_DEVICES=$GPU python3 main_leave_one_out.py $COMMON \
        --alg "$ALG" --model "$MODEL" --unseen_client_id "$UNSEEN" "$@" \
        > "$LOG" 2>&1
    local rc=$?

    if [ $rc -eq 0 ]; then
        echo "[$(date '+%F %T')] [GPU $GPU] DONE   $TAG unseen=$UNSEEN"
        if [ -f "$RESULT" ]; then
            echo "------ Result: $TAG unseen=$UNSEEN ------"
            cat "$RESULT"
            echo "-----------------------------------------"
        fi
    else
        echo "[$(date '+%F %T')] [GPU $GPU] FAIL   $TAG unseen=$UNSEEN  (exit=$rc)"
        tail -5 "$LOG" | sed 's/^/    /'
    fi
    refresh_tables
}

log_method_aggregate() {
    local TAG=$1 ALG=$2 MODEL=$3
    echo "[$(date '+%F %T')] === Aggregate: $TAG ==="
    python3 - <<PY
import os, re
from statistics import mean, pstdev
rows=[]
for u in range(6):
    p='${SAVE_PATH}${ALG}_${MODEL}_unseen{}_seed${SEED}_result.txt'.format(u)
    if not os.path.exists(p): continue
    d={}
    for line in open(p):
        m=re.search(r'([-+]?\d*\.\d+|\d+)', line)
        if not m: continue
        v=float(m.group(1))
        if line.startswith('A_G'): d['A_G']=v
        elif line.startswith('A_P'): d['A_P']=v
        elif line.startswith('A_U'): d['A_U']=v
        elif line.startswith('O '): d['O']=v
    if d: rows.append(d)
if not rows:
    print('  (no folds available)'); raise SystemExit
def stats(k):
    xs=[r[k] for r in rows if k in r]
    if not xs: return '-'
    if len(xs)==1: return f'{xs[0]:.4f}'
    return f'{mean(xs):.4f}±{pstdev(xs):.4f}'
print(f'  Folds available: {len(rows)}/6')
print(f'  A_G = {stats("A_G")}')
print(f'  A_P = {stats("A_P")}')
print(f'  A_U = {stats("A_U")}')
print(f'  O   = {stats("O")}')
PY
    refresh_tables
}

# ─── GPU 0: FedAvg-LoRA (batch of 3) ───
gpu0_queue() {
    # Batch 1: folds 0,1,2 in parallel
    for u in 0 1 2; do
        run_one 0 fedavglora fedavglora biomedclip_lora "$u" \
            --lr 2e-2 --batch 32 --lora_r 8 --lora_alpha 16.0 &
    done
    wait
    # Batch 2: folds 3,4,5 in parallel
    for u in 3 4 5; do
        run_one 0 fedavglora fedavglora biomedclip_lora "$u" \
            --lr 2e-2 --batch 32 --lora_r 8 --lora_alpha 16.0 &
    done
    wait
    log_method_aggregate fedavglora fedavglora biomedclip_lora
}

# ─── GPU 1: FFA-LoRA (batch of 3) ───
gpu1_queue() {
    for u in 0 1 2; do
        run_one 1 ffalora ffalora biomedclip_ffalora "$u" \
            --lr 2e-2 --batch 32 --lora_r 8 --lora_alpha 8.0 &
    done
    wait
    for u in 3 4 5; do
        run_one 1 ffalora ffalora biomedclip_ffalora "$u" \
            --lr 2e-2 --batch 32 --lora_r 8 --lora_alpha 8.0 &
    done
    wait
    log_method_aggregate ffalora ffalora biomedclip_ffalora
}

# ─── GPU 2: LP++ (all 6 folds in parallel, ~3.4GB each) ───
gpu2_queue() {
    for u in 0 1 2 3 4 5; do
        run_one 2 lppp lppp biomedclip_lppp "$u" --batch 32 &
    done
    wait
    log_method_aggregate lppp lppp biomedclip_lppp
}

# ─── GPU 3: BitFit (batch of 3) ───
gpu3_queue() {
    for u in 0 1 2; do
        run_one 3 bitfit bitfit biomedclip_bitfit "$u" \
            --lr 1e-3 --batch 32 &
    done
    wait
    for u in 3 4 5; do
        run_one 3 bitfit bitfit biomedclip_bitfit "$u" \
            --lr 1e-3 --batch 32 &
    done
    wait
    log_method_aggregate bitfit bitfit biomedclip_bitfit
}

echo "================================================================================"
echo "4 Methods Benchmark — PARALLEL FOLDS"
echo "  BiomedCLIP ViT-B/16  iters=$ITERS  seed=$SEED  GPUs=0,1,2,3"
echo "================================================================================"
echo "GPU 0: FedAvg-LoRA   3 folds × 2 batches"
echo "GPU 1: FFA-LoRA      3 folds × 2 batches"
echo "GPU 2: LP++          6 folds × 1 batch (all parallel)"
echo "GPU 3: BitFit        3 folds × 2 batches"
echo "================================================================================"
echo ""

refresh_tables

gpu0_queue & P0=$!
gpu1_queue & P1=$!
gpu2_queue & P2=$!
gpu3_queue & P3=$!

wait $P0 $P1 $P2 $P3

refresh_tables

echo ""
echo "================================================================================"
echo "All 4 methods (24 experiments) completed."
echo "================================================================================"
echo ""
echo "=== results_isic.md ==="
cat ./results_isic.md
echo "================================================================================"
