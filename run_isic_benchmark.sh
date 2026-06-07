#!/bin/bash
# Fed-ISIC2019 Benchmark: 14 methods x 6 unseen clients = 84 experiments
# BiomedCLIP (ViT-B/16); data split 70/10/20; metrics A_G/A_P/A_U/O
#
# Topology: GPUs 0..3 own a serial queue each.
# Within one queue, methods run sequentially; for every method we loop over
# 6 unseen clients. After each single (method, unseen) finishes:
#   - the per-fold result is appended to the master log
#   - tools/aggregate_results.py is called -> refresh results_isic.md/html
# When a method's 6 folds are all done, an extra aggregated block is logged.
# At the end, the final tables are printed and stored.
#
# Usage: nohup bash run_isic_benchmark.sh > ./logs_isic/_master.log 2>&1 &
# Tables (refreshed throughout the run):
#   ./results_isic.md   <- human-readable Markdown (84 fold rows + 14 method rows)
#   ./results_isic.html <- final benchmark HTML table (FedISIC column filled)

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

DATASET=fed_isic2019
ROOT_DIR=/public/qky/datasets/
SAVE_PATH=./cks_isic/
LOG_DIR=./logs_isic/
SEED=0
ITERS=100

mkdir -p "$LOG_DIR" "$SAVE_PATH"
LOCK_DIR="${LOG_DIR}.aggregate_lock"
rm -rf "$LOCK_DIR"

COMMON="--dataset $DATASET --root_dir $ROOT_DIR --save_path $SAVE_PATH --seed $SEED --device cuda --iters $ITERS --wk_iters 1"

# Collision-free aggregator call (mkdir-based lock so parallel queues don't race).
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

    echo "[$(date '+%F %T')] [GPU $GPU] START  $TAG unseen=$UNSEEN  (alg=$ALG model=$MODEL)"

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
        echo "[$(date '+%F %T')] [GPU $GPU] FAIL   $TAG unseen=$UNSEEN  (exit=$rc, tail:)"
        tail -30 "$LOG" | sed 's/^/    /'
    fi
    refresh_tables
}

log_method_aggregate() {
    local TAG=$1 ALG=$2 MODEL=$3
    echo "[$(date '+%F %T')] === Aggregate (mean over completed folds): $TAG ==="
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
        elif line.startswith('O '):  d['O']=v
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

run_method() {
    local GPU=$1 TAG=$2 ALG=$3 MODEL=$4
    shift 4
    for u in 0 1 2 3 4 5; do
        run_one "$GPU" "$TAG" "$ALG" "$MODEL" "$u" "$@"
    done
    log_method_aggregate "$TAG" "$ALG" "$MODEL"
}

gpu0_queue() {
    # ==================== GPU 0 ====================
    # FedAvg Full-FT: AdamW, all visual params trainable (~85M params)
    #   lr=1e-4, weight_decay=0.05 (ViT-B/16 fine-tune standard, BiomedCLIP/DeiT/timm)
    run_method 0 fedavg_fullft fedavg biomedclip --lr 1e-4 --batch 32

    # ZeroShot: no training, frozen model, only 1 iter for evaluation
    run_method 0 zeroshot zeroshot biomedclip_zeroshot --iters 1 --batch 32

    # LP++: lr auto-computed from data eigenvalues (SGD momentum=0.9)
    #   alpha updated every 10 steps with separate auto lr
    #   No --lr needed (ignored internally)
    run_method 0 lppp lppp biomedclip_lppp --batch 32
}

gpu1_queue() {
    # ==================== GPU 1 ====================
    # FedOTP: SGD, 2 groups of 16 prompts (2×16×768 = 24K params)
    #   lr=1e-3 (official: SGD lr=0.001)
    run_method 1 fedotp fedotp biomedclip_otp \
        --lr 1e-3 --batch 32 --n_ctx 16 --ot_eps 0.1 --ot_iters 100

    # PromptFL (CoOp+FedAvg): SGD, 16 context vectors (16×768 = 12K params)
    #   lr=1e-3 (official: SGD lr=0.001)
    run_method 1 promptfl promptfl biomedclip_prompt --lr 1e-3 --batch 32 --n_ctx 16

    # BitFit: AdamW, only bias terms in visual encoder (~50K params)
    #   lr=1e-3 (official: AdamW lr=1e-3)
    run_method 1 bitfit bitfit biomedclip_bitfit --lr 1e-3 --batch 32

    # FedAvg-LoRA: SGD, lora_A+B on Q,V (r=8, ~590K params)
    #   lr=2e-2 (official: SGD lr=0.02)
    run_method 1 fedavglora fedavglora biomedclip_lora \
        --lr 2e-2 --batch 32 --lora_r 8 --lora_alpha 16.0
}

gpu2_queue() {
    # ==================== GPU 2 ====================
    # FedAPT: SGD(momentum=0.9), class-specific prompts + domain classifier
    #   lr=1e-2 (official: SGD momentum=0.9, lr=0.01, wd=1e-5)
    run_method 2 fedapt fedapt biomedclip_apt --lr 1e-2 --batch 32 --n_ctx 16

    # CLIP-Adapter: Adam, bottleneck adapter (512→128→512, ~131K params)
    #   lr=3e-4 (official: Adam lr=0.0003)
    run_method 2 clipadapter clipadapter biomedclip_adapter --lr 3e-4 --batch 32

    # FedSA-LoRA: SGD, lora_A+B trainable, only A aggregated (r=8, ~590K params)
    #   lr=2e-2 (official: SGD lr=0.02)
    run_method 2 fedsalora fedsalora biomedclip_lora \
        --lr 2e-2 --batch 32 --lora_r 8 --lora_alpha 16.0

    # FFA-LoRA: SGD, only lora_B trainable (~295K params)
    #   lr=2e-2 (official: SGD lr=0.02)
    run_method 2 ffalora ffalora biomedclip_ffalora \
        --lr 2e-2 --batch 32 --lora_r 8 --lora_alpha 8.0
}

gpu3_queue() {
    # ==================== GPU 3 ====================
    # FACMIC: Adam(beta2=0.98), attention adapter (512→512→512, ~525K params)
    #   lr=5e-5 (official: Adam lr=5e-5, betas=(0.9,0.98), eps=1e-6, wd=0.02)
    run_method 3 facmic facmic biomedclip_facmic --lr 5e-5 --batch 32

    # FedCLIP: Adam, attention adapter (512→512→512, ~525K params)
    #   official: Adam(lr=5e-5, betas=(0.9,0.98), eps=1e-6, wd=0.2), iters=300
    run_method 3 fedclip fedclip biomedclip_fedclip --iters 300 --batch 32

    # Last-K Blocks: AdamW, last 4 ViT blocks QKVO+FFN (~28M params)
    #   lr=1e-4 (full backbone fine-tuning range)
    run_method 3 lastkblocks lastkblocks biomedclip_lastkblocks \
        --lr 1e-4 --batch 32 --last_k 4
}

echo "================================================================================"
echo "Fed-ISIC2019 Benchmark - 14 methods x 6 unseen = 84 single experiments"
echo "  BiomedCLIP ViT-B/16  iters=$ITERS  seed=$SEED  GPUs=0,1,2,3"
echo "================================================================================"
echo "GPU 0: fedavg_fullft -> zeroshot(1iter) -> lppp(auto-lr)"
echo "GPU 1: fedotp -> promptfl -> bitfit -> fedavglora"
echo "GPU 2: fedapt -> clipadapter -> fedsalora -> ffalora"
echo "GPU 3: facmic -> fedclip -> lastkblocks"
echo "Live tables : ./results_isic.md  ./results_isic.html (refreshed after every fold)"
echo "================================================================================"
echo ""

refresh_tables  # initialize empty tables

gpu0_queue & P0=$!
gpu1_queue & P1=$!
gpu2_queue & P2=$!
gpu3_queue & P3=$!

wait $P0 $P1 $P2 $P3

refresh_tables

echo ""
echo "================================================================================"
echo "All 84 single experiments completed."
echo "================================================================================"
echo ""
echo "=== results_isic.md (final) ==="
cat ./results_isic.md
echo ""
echo "=== results_isic.html (final) saved at ./results_isic.html ==="
echo "================================================================================"
echo "Benchmark finished!"
echo "================================================================================"
