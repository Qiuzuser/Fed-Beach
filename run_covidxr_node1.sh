#!/bin/bash
# Fast parallel run: split methods across multiple nodes
# Usage: sbatch --partition=XX --nodelist=XX --gres=gpu:nvidia:N run_covidxr_fast_gpuX.sh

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
# Node 1 (a100 g02, 4 GPUs): fedavg, promptfl, bitfit, fedclip
run_all_folds 0 fedavg biomedclip --lr 1e-4 --wk_iters 1 --batch 32 &
run_all_folds 1 promptfl biomedclip_prompt --lr 1e-3 --wk_iters 1 --batch 32 --n_ctx 16 &
run_all_folds 2 bitfit biomedclip_bitfit --lr 1e-3 --wk_iters 1 --batch 32 &
run_all_folds 3 fedclip biomedclip_fedclip --lr 1e-3 --wk_iters 1 --batch 32 &
wait
echo "Node1 done"
