#!/bin/bash
# Resume Camelyon17 benchmark on GPU 0/1/2 - only run experiments that are NOT yet completed.
# Completed = has _result.txt. In-progress = has _last.pth but no _result.txt (will resume).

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

is_done() {
    local alg=$1 model=$2 unseen=$3
    local result_file="${SAVE_PATH}/${alg}_${model}_unseen${unseen}_seed${SEED}_result.txt"
    [ -f "$result_file" ]
}

run_exp() {
    local gpu=$1 alg=$2 model=$3 unseen=$4
    shift 4
    local extra_args="$@"
    local logfile="${LOG_DIR}/${alg}_unseen${unseen}.log"

    if is_done $alg $model $unseen; then
        echo "[GPU $gpu] SKIP $alg unseen=$unseen (already done)"
        return 0
    fi

    echo "[GPU $gpu] Starting $alg unseen=$unseen" | tee -a "${LOG_DIR}/run_master_resume.log"
    CUDA_VISIBLE_DEVICES=$gpu $PYTHON -u main_leave_one_out.py \
        --dataset $DATASET --root_dir $ROOT_DIR \
        --save_path $SAVE_PATH --seed $SEED --device cuda \
        --iters $ITERS \
        --patience $PATIENCE --resume \
        --alg $alg --model $model \
        --unseen_client_id $unseen \
        $extra_args >> "$logfile" 2>&1
    echo "[GPU $gpu] Done $alg unseen=$unseen" | tee -a "${LOG_DIR}/run_master_resume.log"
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
# GPU 0: fedavg(4left) + promptfl(5) + fedpgp(5) + fedtpg(5) = 19
# ============================================================
gpu0() {
    run_all_folds 0 fedavg biomedclip --lr 1e-4 --wk_iters 1 --batch 32
    run_all_folds 0 promptfl biomedclip_prompt --lr 1e-3 --wk_iters 1 --batch 32 --n_ctx 16
    run_all_folds 0 fedpgp biomedclip_fedpgp --lr 1e-3 --wk_iters 1 --batch 32 --n_ctx 16
    run_all_folds 0 fedtpg biomedclip_fedtpg --lr 3e-3 --wk_iters 1 --batch 32 --n_ctx 16
}

# ============================================================
# GPU 1: fedclip(2left) + fedmedclip(5) + faaclip(5) + fedavglora(5) + fedsalora(5) = 22
# ============================================================
gpu1() {
    run_all_folds 1 fedclip biomedclip_fedclip --wk_iters 1 --batch 32
    run_all_folds 1 fedmedclip biomedclip_fedmedclip --lr 5e-4 --wk_iters 1 --batch 32
    run_all_folds 1 faaclip biomedclip_faaclip --lr 5e-5 --wk_iters 1 --batch 32
    run_all_folds 1 fedavglora biomedclip_lora --lr 2e-2 --wk_iters 10 --batch 32 --lora_r 8 --lora_alpha 16.0
    run_all_folds 1 fedsalora biomedclip_lora --lr 2e-2 --wk_iters 10 --batch 32 --lora_r 8 --lora_alpha 16.0
}

# ============================================================
# GPU 2: ffalora(5) + lastkblocks(5) + fedselect(5) + surgicalft(5) + bitfit(5) = 25
# ============================================================
gpu2() {
    run_all_folds 2 ffalora biomedclip_ffalora --lr 2e-1 --wk_iters 10 --batch 32 --lora_r 8 --lora_alpha 8.0
    run_all_folds 2 lastkblocks biomedclip_lastkblocks --lr 1e-4 --wk_iters 1 --batch 32 --last_k 4
    run_all_folds 2 fedselect biomedclip_fedselect --lr 1e-3 --wk_iters 1 --batch 32
    run_all_folds 2 surgicalft biomedclip_surgicalft --lr 1e-3 --wk_iters 1 --batch 32
    run_all_folds 2 bitfit biomedclip_bitfit --lr 1e-3 --wk_iters 1 --batch 32
}

# Launch 3 GPUs in parallel
echo "==========================================" | tee "${LOG_DIR}/run_master_resume.log"
echo "Fed-Camelyon17 RESUME: GPU 0/1/2, skip completed" | tee -a "${LOG_DIR}/run_master_resume.log"
echo "  Completed: $(ls ${SAVE_PATH}/*_result.txt 2>/dev/null | wc -l)/75" | tee -a "${LOG_DIR}/run_master_resume.log"
echo "  iters=$ITERS  patience=$PATIENCE" | tee -a "${LOG_DIR}/run_master_resume.log"
echo "==========================================" | tee -a "${LOG_DIR}/run_master_resume.log"

gpu0 &
gpu1 &
gpu2 &

wait
echo "All remaining experiments completed!" | tee -a "${LOG_DIR}/run_master_resume.log"

# Aggregate results
$PYTHON tools/aggregate_results.py --save_dir "$SAVE_PATH" --md_out results_camelyon17.md --html_out results_camelyon17.html
$PYTHON tools/plot_curves.py --all --save_dir "$SAVE_PATH"

echo "Results saved to results_camelyon17.md"
