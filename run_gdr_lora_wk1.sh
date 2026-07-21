#!/bin/bash
#SBATCH --partition=a100,a800,h100
#SBATCH --job-name=gdr_lora_wk1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --output=/share/public/qky/code/PersonalizedFL/PersonalizedFL/CLIP/GDR/logs/lora_wk1_%j.out
#SBATCH --error=/share/public/qky/code/PersonalizedFL/PersonalizedFL/CLIP/GDR/logs/lora_wk1_%j.err

# Re-run 3 LoRA methods × 6 folds = 18 experiments on GDR with wk_iters=1.
# Early stopping patience=3, resume enabled.

set -e

source /etc/profile.d/modules.sh
module load cuda/12.4 2>/dev/null || true
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate pfl

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

cd /share/public/qky/code/PersonalizedFL/PersonalizedFL

DATASET="fed_gdr"
ROOT_DIR="/share/public/qky/datasets/datasets/"
SAVE_PATH="./CLIP/GDR/"
SEED=0
ITERS=300
WK_ITERS=1
PATIENCE=3
LOG_DIR="./CLIP/GDR/logs"

mkdir -p "$SAVE_PATH" "$LOG_DIR"

run_exp() {
    local alg=$1 model=$2 unseen=$3
    shift 3
    local extra_args="$@"
    local logfile="${LOG_DIR}/${alg}_wk1_unseen${unseen}.log"

    echo "[$(date)] Starting $alg unseen=$unseen (wk_iters=$WK_ITERS)"
    python -u main_leave_one_out.py \
        --dataset $DATASET --root_dir $ROOT_DIR \
        --save_path $SAVE_PATH --seed $SEED --device cuda \
        --iters $ITERS --wk_iters $WK_ITERS \
        --patience $PATIENCE --resume \
        --alg $alg --model $model \
        --unseen_client_id $unseen \
        $extra_args > "$logfile" 2>&1
    echo "[$(date)] Done $alg unseen=$unseen"
}

run_all_folds() {
    local alg=$1 model=$2
    shift 2
    local extra_args="$@"
    for unseen in 0 1 2 3 4 5; do
        run_exp $alg $model $unseen $extra_args
    done
}

echo "=========================================="
echo "GDR LoRA rerun: wk_iters=$WK_ITERS, patience=$PATIENCE"
echo "  Methods: fedavglora, fedsalora, ffalora"
echo "  iters=$ITERS, resume=yes"
echo "=========================================="

# FedAvg-LoRA: SGD, lr=2e-2, r=8, alpha=16
run_all_folds fedavglora biomedclip_lora --lr 2e-2 --batch 32 --lora_r 8 --lora_alpha 16.0

# FedSA-LoRA: SGD, lr=2e-2, r=8, alpha=16
run_all_folds fedsalora biomedclip_lora --lr 2e-2 --batch 32 --lora_r 8 --lora_alpha 16.0

# FFA-LoRA: SGD, lr=2e-1, r=8, alpha=8
run_all_folds ffalora biomedclip_ffalora --lr 2e-1 --batch 32 --lora_r 8 --lora_alpha 8.0

echo "All LoRA experiments (wk_iters=1) completed!"

# Aggregate results
python tools/aggregate_results.py --save_dir "$SAVE_PATH" --md_out results_gdr.md --html_out results_gdr.html

echo "Results saved to results_gdr.md"
