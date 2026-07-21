#!/bin/bash
# Run all 12 methods × 6 folds = 72 experiments, 300 rounds each.
# GPU 0/1/2/3 parallel, sequential within each GPU (avoid OOM).
# Early stopping: patience=20 eval rounds (200 actual training rounds without improvement).
# Resume: --resume flag enables checkpoint-based continuation.
# Results saved to CLIP/ISIC/ directory.
# After each single experiment completes, results_isic.md is updated immediately.

cd /public/qky/fed/PersonalizedFL

DATASET="fed_isic2019"
ROOT_DIR="/public/qky/datasets/"
SAVE_PATH="./CLIP/ISIC/"
SEED=0
ITERS=300
WK_ITERS=1
PATIENCE=20
LOG_DIR="./CLIP/ISIC/logs"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

mkdir -p "$SAVE_PATH" "$LOG_DIR"

# Lock file for aggregate (prevent concurrent writes to results_isic.md)
LOCK="/tmp/aggregate_results.lock"

aggregate() {
    (
        flock -x 200
        python tools/aggregate_results.py --save_dir "$SAVE_PATH" --md_out results_isic.md --html_out results_isic.html 2>/dev/null
    ) 200>"$LOCK"
}

run_exp() {
    local gpu=$1 alg=$2 model=$3 unseen=$4
    shift 4
    local extra_args="$@"
    local logfile="${LOG_DIR}/${alg}_unseen${unseen}.log"

    echo "[GPU $gpu] Starting $alg unseen=$unseen"
    CUDA_VISIBLE_DEVICES=$gpu python -u main_leave_one_out.py \
        --dataset $DATASET --root_dir $ROOT_DIR \
        --save_path $SAVE_PATH --seed $SEED --device cuda \
        --iters $ITERS --wk_iters $WK_ITERS \
        --patience $PATIENCE --resume \
        --alg $alg --model $model \
        --unseen_client_id $unseen \
        $extra_args > "$logfile" 2>&1

    echo "[GPU $gpu] Done $alg unseen=$unseen -> updating results_isic.md"
    aggregate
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
# GPU 0: zeroshot, fedavg, promptfl
# ============================================================
gpu0() {
    # Zero-shot: only 1 iter needed (no training)
    run_all_folds 0 zeroshot biomedclip_zeroshot --iters 1 --batch 32

    # FedAvg Full-FT: AdamW, lr=1e-4
    run_all_folds 0 fedavg biomedclip --lr 1e-4 --batch 32

    # PromptFL: SGD(m=0.9, wd=5e-4), lr=1e-3
    run_all_folds 0 promptfl biomedclip_prompt --lr 1e-3 --batch 32 --n_ctx 16
}

# ============================================================
# GPU 1: fedapt, fedclip, clipadapter
# ============================================================
gpu1() {
    # FedAPT: SGD(m=0.9, wd=1e-5), lr=1e-2
    run_all_folds 1 fedapt biomedclip_apt --lr 1e-2 --batch 32 --n_ctx 16

    # FedCLIP: Adam (lr hardcoded 5e-5 in code)
    run_all_folds 1 fedclip biomedclip_fedclip --batch 32

    # CLIP-Adapter: Adam(wd=5e-4), lr=3e-4
    run_all_folds 1 clipadapter biomedclip_adapter --lr 3e-4 --batch 32
}

# ============================================================
# GPU 2: facmic, bitfit, lastkblocks
# ============================================================
gpu2() {
    # FACMIC: Adam(b=0.9/0.98, e=1e-6, wd=0.02), lr=5e-5
    run_all_folds 2 facmic biomedclip_facmic --lr 5e-5 --batch 32

    # BitFit: AdamW, lr=1e-3
    run_all_folds 2 bitfit biomedclip_bitfit --lr 1e-3 --batch 32

    # Last-K Blocks: AdamW, lr=1e-4, last_k=4
    run_all_folds 2 lastkblocks biomedclip_lastkblocks --lr 1e-4 --batch 32 --last_k 4
}

# ============================================================
# GPU 3: fedavglora, fedsalora, ffalora
# ============================================================
gpu3() {
    # FedAvg-LoRA: SGD, lr=2e-2, r=8, alpha=16
    run_all_folds 3 fedavglora biomedclip_lora --lr 2e-2 --batch 32 --lora_r 8 --lora_alpha 16.0

    # FedSA-LoRA: SGD, lr=2e-2, r=8, alpha=16
    run_all_folds 3 fedsalora biomedclip_lora --lr 2e-2 --batch 32 --lora_r 8 --lora_alpha 16.0

    # FFA-LoRA: SGD, lr=2e-1, r=8, alpha=8
    run_all_folds 3 ffalora biomedclip_ffalora --lr 2e-1 --batch 32 --lora_r 8 --lora_alpha 8.0
}

# Launch 4 GPUs in parallel
echo "=========================================="
echo "Starting 12 methods x 6 folds = 72 experiments"
echo "  iters=$ITERS  patience=$PATIENCE  GPUs=0,1,2,3"
echo "  save_path=$SAVE_PATH"
echo "  results updated after each experiment"
echo "=========================================="

gpu0 &
gpu1 &
gpu2 &
gpu3 &

wait
echo "All experiments completed!"
aggregate
echo "Final results saved to results_isic.md"
