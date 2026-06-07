#!/bin/bash
# Run all 12 methods × 6 folds = 72 experiments on Fed-GDR, 300 rounds each.
# GPU 0/1/2/3 parallel, sequential within each GPU (avoid OOM).
# Early stopping: patience=20 eval rounds (200 actual training rounds without improvement).
# Resume: --resume flag enables checkpoint-based continuation.
# LoRA methods use wk_iters=10 (matching official FedSA-LoRA repo).
# Results saved to CLIP/GDR/ directory.

set -e

cd /public/qky/fed/PersonalizedFL

DATASET="fed_gdr"
ROOT_DIR="/public/qky/datasets/"
SAVE_PATH="./CLIP/GDR/"
SEED=0
ITERS=300
PATIENCE=20
LOG_DIR="./CLIP/GDR/logs"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

mkdir -p "$SAVE_PATH" "$LOG_DIR"

run_exp() {
    local gpu=$1 alg=$2 model=$3 unseen=$4
    shift 4
    local extra_args="$@"
    local logfile="${LOG_DIR}/${alg}_unseen${unseen}.log"

    echo "[GPU $gpu] Starting $alg unseen=$unseen"
    CUDA_VISIBLE_DEVICES=$gpu python -u main_leave_one_out.py \
        --dataset $DATASET --root_dir $ROOT_DIR \
        --save_path $SAVE_PATH --seed $SEED --device cuda \
        --iters $ITERS \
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
# GPU 0: zeroshot, fedavg, promptfl, facmic, bitfit, lastkblocks
# ============================================================
gpu0() {
    # Zero-shot: only 1 iter needed (no training)
    run_all_folds 0 zeroshot biomedclip_zeroshot --iters 1 --wk_iters 1 --batch 32

    # FedAvg Full-FT: AdamW, lr=1e-4
    run_all_folds 0 fedavg biomedclip --lr 1e-4 --wk_iters 1 --batch 32

    # PromptFL: SGD(m=0.9, wd=5e-4), lr=1e-3
    run_all_folds 0 promptfl biomedclip_prompt --lr 1e-3 --wk_iters 1 --batch 32 --n_ctx 16

    # FACMIC: Adam(β=0.9/0.98, ε=1e-6, wd=0.02), lr=5e-5
    run_all_folds 0 facmic biomedclip_facmic --lr 5e-5 --wk_iters 1 --batch 32

    # BitFit: AdamW, lr=1e-3
    run_all_folds 0 bitfit biomedclip_bitfit --lr 1e-3 --wk_iters 1 --batch 32

    # Last-K Blocks: AdamW, lr=1e-4, last_k=4
    run_all_folds 0 lastkblocks biomedclip_lastkblocks --lr 1e-4 --wk_iters 1 --batch 32 --last_k 4
}

# ============================================================
# GPU 1: fedapt, fedclip, clipadapter, fedavglora, fedsalora, ffalora
# ============================================================
gpu1() {
    # FedAPT: SGD(m=0.9, wd=1e-5), lr=1e-2
    run_all_folds 1 fedapt biomedclip_apt --lr 1e-2 --wk_iters 1 --batch 32 --n_ctx 16

    # FedCLIP: Adam (lr hardcoded 5e-5 in code)
    run_all_folds 1 fedclip biomedclip_fedclip --wk_iters 1 --batch 32

    # CLIP-Adapter: Adam(wd=5e-4), lr=3e-4
    run_all_folds 1 clipadapter biomedclip_adapter --lr 3e-4 --wk_iters 1 --batch 32

    # FedAvg-LoRA: SGD, lr=2e-2, r=8, alpha=16, wk_iters=10
    run_all_folds 1 fedavglora biomedclip_lora --lr 2e-2 --wk_iters 10 --batch 32 --lora_r 8 --lora_alpha 16.0

    # FedSA-LoRA: SGD, lr=2e-2, r=8, alpha=16, wk_iters=10
    run_all_folds 1 fedsalora biomedclip_lora --lr 2e-2 --wk_iters 10 --batch 32 --lora_r 8 --lora_alpha 16.0

    # FFA-LoRA: SGD, lr=2e-1, r=8, alpha=8, wk_iters=10
    run_all_folds 1 ffalora biomedclip_ffalora --lr 2e-1 --wk_iters 10 --batch 32 --lora_r 8 --lora_alpha 8.0
}

# Launch 2 GPUs in parallel
echo "=========================================="
echo "Fed-GDR Benchmark: 12 methods × 6 folds = 72 experiments"
echo "  iters=$ITERS  patience=$PATIENCE  GPUs=0,1"
echo "  LoRA methods: wk_iters=10"
echo "  Non-LoRA methods: wk_iters=1"
echo "  save_path=$SAVE_PATH"
echo "=========================================="

gpu0 &
gpu1 &

wait
echo "All experiments completed!"
echo "Running result aggregation..."

# Aggregate results to results_gdr.md
python tools/aggregate_results.py --save_dir "$SAVE_PATH" --md_out results_gdr.md --html_out results_gdr.html

# Generate loss curves for all experiments
python tools/plot_curves.py --mode batch --save_dir "$SAVE_PATH"

echo "Results saved to results_gdr.md"
echo "Loss curves generated in $SAVE_PATH"
