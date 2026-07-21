#!/bin/bash
#SBATCH --job-name=covidxr
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --gres=gpu:nvidia:4
#SBATCH --cpus-per-task=16
#SBATCH --time=2-00:00:00
#SBATCH --output=CLIP/COVIDXR/logs/slurm_%j.out
#SBATCH --error=CLIP/COVIDXR/logs/slurm_%j.err

# Run all methods × 5 folds for Fed-COVID-XR label-heterogeneous benchmark.
# 4 GPUs parallel, sequential within each GPU.
# Early stopping: patience=3 eval rounds.
# Resume: --resume flag enables checkpoint-based continuation.

set -e

cd /share/public/qky/code/PersonalizedFL/PersonalizedFL

DATASET="fed_covidxr"
ROOT_DIR="/share/public/qky/datasets/"
SAVE_PATH="./CLIP/COVIDXR/"
SEED=0
ITERS=300
PATIENCE=3
LOG_DIR="./CLIP/COVIDXR/logs"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

mkdir -p "$SAVE_PATH" "$LOG_DIR"

# Activate conda env
eval "$(/share/home/uh100-1/apps/miniconda3/condabin/conda shell.bash hook)" && conda activate pfl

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
    for unseen in 0 1 2 3 4; do
        run_exp $gpu $alg $model $unseen $extra_args
    done
}

# ============================================================
# GPU 0: zeroshot, fedavg, promptfl, bitfit
# ============================================================
gpu0() {
    run_all_folds 0 zeroshot biomedclip_zeroshot --iters 1 --wk_iters 1 --batch 32
    run_all_folds 0 fedavg biomedclip --lr 1e-4 --wk_iters 1 --batch 32
    run_all_folds 0 promptfl biomedclip_prompt --lr 1e-3 --wk_iters 1 --batch 32 --n_ctx 16
    run_all_folds 0 bitfit biomedclip_bitfit --lr 1e-3 --wk_iters 1 --batch 32
}

# ============================================================
# GPU 1: fedavglora, fedsalora, ffalora
# ============================================================
gpu1() {
    run_all_folds 1 fedavglora biomedclip_lora --lr 1e-3 --wk_iters 10 --batch 32 --lora_r 8
    run_all_folds 1 fedsalora biomedclip_lora --lr 1e-3 --wk_iters 10 --batch 32 --lora_r 8
    run_all_folds 1 ffalora biomedclip_ffalora --lr 1e-3 --wk_iters 10 --batch 32 --lora_r 8
}

# ============================================================
# GPU 2: facmic, fedclip, fedapt, clipadapter
# ============================================================
gpu2() {
    run_all_folds 2 facmic biomedclip_facmic --lr 5e-5 --wk_iters 1 --batch 32
    run_all_folds 2 fedclip biomedclip_fedclip --lr 1e-3 --wk_iters 1 --batch 32
    run_all_folds 2 fedapt biomedclip_apt --lr 1e-2 --wk_iters 1 --batch 32 --n_ctx 4
    run_all_folds 2 clipadapter biomedclip_adapter --lr 1e-3 --wk_iters 1 --batch 32
}

# ============================================================
# GPU 3: lastkblocks, fedpgp, otp, fedtpg
# ============================================================
gpu3() {
    run_all_folds 3 lastkblocks biomedclip_lastkblocks --lr 1e-4 --wk_iters 1 --batch 32 --last_k 4
    run_all_folds 3 fedpgp biomedclip_fedpgp --lr 1e-3 --wk_iters 1 --batch 32 --n_ctx 16
    run_all_folds 3 otp biomedclip_otp --lr 1e-3 --wk_iters 1 --batch 32 --n_ctx 16
    run_all_folds 3 fedtpg biomedclip_fedtpg --lr 1e-3 --wk_iters 1 --batch 32 --n_ctx 4
}

# Launch all 4 GPUs in parallel
gpu0 &
gpu1 &
gpu2 &
gpu3 &

wait
echo "All COVID-XR experiments completed!"

# Plot loss curves for all experiments
echo "Plotting loss curves..."
python util/plot_loss.py "$SAVE_PATH"
echo "All done!"
