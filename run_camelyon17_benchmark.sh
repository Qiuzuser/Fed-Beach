#!/bin/bash
# Run all 15 methods × 5 folds = 75 experiments on Fed-Camelyon17, 300 rounds each.
# GPU 0/1 parallel, sequential within each GPU.
# Early stopping: patience=30 (if no improvement for 30 eval rounds = 300 training rounds).
# Resume: --resume flag enables checkpoint-based continuation.
# LoRA methods use wk_iters=10 (matching official FedSA-LoRA repo).
# Results saved to CLIP/Camelyon17/ directory.

set -e

cd /public/qky/fed/PersonalizedFL

PYTHON=/root/miniconda3/envs/qkyfedllm/bin/python
DATASET="fed_camelyon17"
ROOT_DIR="/public/qky/datasets/"
SAVE_PATH="./CLIP/Camelyon17/"
SEED=0
ITERS=300
PATIENCE=3
LOG_DIR="./CLIP/Camelyon17/logs"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

mkdir -p "$SAVE_PATH" "$LOG_DIR"

run_exp() {
    local gpu=$1 alg=$2 model=$3 unseen=$4
    shift 4
    local extra_args="$@"
    local logfile="${LOG_DIR}/${alg}_unseen${unseen}.log"

    echo "[GPU $gpu] Starting $alg unseen=$unseen"
    CUDA_VISIBLE_DEVICES=$gpu $PYTHON -u main_leave_one_out.py \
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
    for unseen in 0 1 2 3 4; do
        run_exp $gpu $alg $model $unseen $extra_args
    done
}

# ============================================================
# GPU 2: Baselines + Prompt (5 methods)
# ============================================================
gpu2() {
    # Zero-shot: only 1 iter needed
    run_all_folds 2 zeroshot biomedclip_zeroshot --iters 1 --wk_iters 1 --batch 32

    # FedAvg Full-FT: AdamW, lr=1e-4
    run_all_folds 2 fedavg biomedclip --lr 1e-4 --wk_iters 1 --batch 32

    # PromptFL: SGD(m=0.9, wd=5e-4), lr=1e-3
    run_all_folds 2 promptfl biomedclip_prompt --lr 1e-3 --wk_iters 1 --batch 32 --n_ctx 16

    # FedPGP: SGD(m=0.9, wd=5e-4), lr=1e-3
    run_all_folds 2 fedpgp biomedclip_fedpgp --lr 1e-3 --wk_iters 1 --batch 32 --n_ctx 16

    # FedTPG: SGD, lr=3e-3
    run_all_folds 2 fedtpg biomedclip_fedtpg --lr 3e-3 --wk_iters 1 --batch 32 --n_ctx 16
}

# ============================================================
# GPU 3: Adapter + LoRA-part1 (5 methods)
# ============================================================
gpu3() {
    # FedCLIP: Adam (lr hardcoded 5e-5 in code)
    run_all_folds 3 fedclip biomedclip_fedclip --wk_iters 1 --batch 32

    # FedMedCLIP: lr=5e-4
    run_all_folds 3 fedmedclip biomedclip_fedmedclip --lr 5e-4 --wk_iters 1 --batch 32

    # FAA-CLIP: lr=5e-5
    run_all_folds 3 faaclip biomedclip_faaclip --lr 5e-5 --wk_iters 1 --batch 32

    # FedAvg-LoRA: SGD, lr=2e-2, r=8, alpha=16, wk_iters=10
    run_all_folds 3 fedavglora biomedclip_lora --lr 2e-2 --wk_iters 10 --batch 32 --lora_r 8 --lora_alpha 16.0

    # FedSA-LoRA: SGD, lr=2e-2, r=8, alpha=16, wk_iters=10
    run_all_folds 3 fedsalora biomedclip_lora --lr 2e-2 --wk_iters 10 --batch 32 --lora_r 8 --lora_alpha 16.0
}

# ============================================================
# GPU 5: LoRA-part2 + Selective (5 methods)
# ============================================================
gpu5() {
    # FFA-LoRA: SGD, lr=2e-1, r=8, alpha=8, wk_iters=10
    run_all_folds 5 ffalora biomedclip_ffalora --lr 2e-1 --wk_iters 10 --batch 32 --lora_r 8 --lora_alpha 8.0

    # Selective Layer FT (Last-K Blocks): AdamW, lr=1e-4, last_k=4
    run_all_folds 5 lastkblocks biomedclip_lastkblocks --lr 1e-4 --wk_iters 1 --batch 32 --last_k 4

    # FedSelect: SGD, lr=1e-3
    run_all_folds 5 fedselect biomedclip_fedselect --lr 1e-3 --wk_iters 1 --batch 32

    # Surgical FT: SGD, lr=1e-3
    run_all_folds 5 surgicalft biomedclip_surgicalft --lr 1e-3 --wk_iters 1 --batch 32

    # BitFit: AdamW, lr=1e-3
    run_all_folds 5 bitfit biomedclip_bitfit --lr 1e-3 --wk_iters 1 --batch 32
}

# Launch 3 GPUs in parallel
echo "=========================================="
echo "Fed-Camelyon17 Benchmark: 15 methods × 5 folds = 75 experiments"
echo "  iters=$ITERS  patience=$PATIENCE  GPUs=2,3,5"
echo "  LoRA methods: wk_iters=10"
echo "  Non-LoRA methods: wk_iters=1"
echo "  save_path=$SAVE_PATH"
echo "=========================================="

gpu2 &
gpu3 &
gpu5 &

wait
echo "All experiments completed!"
echo "Running result aggregation..."

# Aggregate results
$PYTHON tools/aggregate_results.py --save_dir "$SAVE_PATH" --md_out results_camelyon17.md --html_out results_camelyon17.html

# Generate loss curves
$PYTHON tools/plot_curves.py --all --save_dir "$SAVE_PATH"

echo "Results saved to results_camelyon17.md"
echo "Loss curves generated in $SAVE_PATH"
