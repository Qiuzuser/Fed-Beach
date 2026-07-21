#!/bin/bash
#SBATCH --job-name=cxr_ser1
#SBATCH --partition=a100
#SBATCH --gres=gpu:nvidia:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=./CLIP/COVIDXR/logs/serial_a100_%j.out
#SBATCH --error=./CLIP/COVIDXR/logs/serial_a100_%j.err
set -e
cd /share/public/qky/code/PersonalizedFL/PersonalizedFL
DATASET="fed_covidxr"; ROOT_DIR="/share/public/qky/datasets/"
SAVE_PATH="./CLIP/COVIDXR/"; SEED=0; ITERS=300; PATIENCE=3
LOG_DIR="./CLIP/COVIDXR/logs"
export HF_HUB_OFFLINE=1; export TRANSFORMERS_OFFLINE=1
eval "$(/share/home/uh100-1/apps/miniconda3/condabin/conda shell.bash hook)" && conda activate pfl
mkdir -p "$SAVE_PATH" "$LOG_DIR"
run_exp() {
    local alg=$1 model=$2 unseen=$3; shift 3
    local logfile="${LOG_DIR}/${alg}_unseen${unseen}.log"
    echo "[$(date)] Starting $alg unseen=$unseen"
    CUDA_VISIBLE_DEVICES=0 python -u main_leave_one_out.py \
        --dataset $DATASET --root_dir $ROOT_DIR --save_path $SAVE_PATH \
        --seed $SEED --device cuda --iters $ITERS --patience $PATIENCE --resume \
        --alg $alg --model $model --unseen_client_id $unseen "$@" >> "$logfile" 2>&1 || echo "[WARN] $alg u=$unseen failed, continuing"
    echo "[$(date)] Done $alg unseen=$unseen"
}
# CORRECTED params matching original node scripts. High-iter folds first.
run_exp fedtpg biomedclip_fedtpg 3 --lr 1e-3 --wk_iters 1 --batch 32 --n_ctx 4
run_exp fedavglora biomedclip_lora 3 --lr 1e-3 --wk_iters 1 --batch 32 --lora_r 8
run_exp fedpgp biomedclip_fedpgp 1 --lr 1e-3 --wk_iters 1 --batch 32 --n_ctx 16
run_exp bitfit biomedclip_bitfit 2 --lr 1e-3 --wk_iters 1 --batch 32
run_exp fedapt biomedclip_apt 2 --lr 1e-2 --wk_iters 1 --batch 32 --n_ctx 4
run_exp fedavg biomedclip 2 --lr 1e-4 --wk_iters 1 --batch 32
run_exp lastkblocks biomedclip_lastkblocks 3 --lr 1e-4 --wk_iters 1 --batch 32 --last_k 4
run_exp ffalora biomedclip_ffalora 4 --lr 1e-3 --wk_iters 1 --batch 32 --lora_r 8
run_exp lastkblocks biomedclip_lastkblocks 4 --lr 1e-4 --wk_iters 1 --batch 32 --last_k 4
echo "serial_a100 done"
