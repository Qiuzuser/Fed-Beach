#!/bin/bash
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

eval "$(/share/home/uh100-1/apps/miniconda3/condabin/conda shell.bash hook)" && conda activate pfl
mkdir -p "$SAVE_PATH" "$LOG_DIR"

for unseen in 0 1 2 3 4; do
    logfile="${LOG_DIR}/fedotp_unseen${unseen}.log"
    echo "Starting fedotp unseen=$unseen"
    CUDA_VISIBLE_DEVICES=0 python -u main_leave_one_out.py \
        --dataset $DATASET --root_dir $ROOT_DIR \
        --save_path $SAVE_PATH --seed $SEED --device cuda \
        --iters $ITERS --patience $PATIENCE --resume \
        --alg fedotp --model biomedclip_otp --unseen_client_id $unseen \
        --lr 1e-3 --wk_iters 1 --batch 32 --n_ctx 16 > "$logfile" 2>&1
    echo "Done fedotp unseen=$unseen"
done
echo "OTP done"
