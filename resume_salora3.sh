#!/bin/bash
#SBATCH --job-name=cx_salora3
#SBATCH --partition=a800
#SBATCH --gres=gpu:nvidia:2
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=./CLIP/COVIDXR/logs/resume_salora3_%j.out
#SBATCH --error=./CLIP/COVIDXR/logs/resume_salora3_%j.err

set -e
cd /share/public/qky/code/PersonalizedFL/PersonalizedFL
DATASET="fed_covidxr"
ROOT_DIR="/share/public/qky/datasets/"
SAVE_PATH="./CLIP/COVIDXR/"
SEED=0; ITERS=300; PATIENCE=3
LOG_DIR="./CLIP/COVIDXR/logs"
export HF_HUB_OFFLINE=1; export TRANSFORMERS_OFFLINE=1
eval "$(/share/home/uh100-1/apps/miniconda3/condabin/conda shell.bash hook)" && conda activate pfl
mkdir -p "$SAVE_PATH" "$LOG_DIR"

run_exp() {
    local gpu=$1 alg=$2 model=$3 unseen=$4; shift 4
    local extra_args="$@"
    local logfile="${LOG_DIR}/${alg}_unseen${unseen}.log"
    echo "[GPU $gpu] Starting $alg unseen=$unseen"
    CUDA_VISIBLE_DEVICES=$gpu python -u main_leave_one_out.py \
        --dataset $DATASET --root_dir $ROOT_DIR --save_path $SAVE_PATH \
        --seed $SEED --device cuda --iters $ITERS --patience $PATIENCE --resume \
        --alg $alg --model $model --unseen_client_id $unseen \
        $extra_args >> "$logfile" 2>&1
    echo "[GPU $gpu] Done $alg unseen=$unseen"
}


run_exp 0 fedsalora biomedclip_lora 4 --lr 1e-3 --wk_iters 1 --batch 32 --lora_r 8 &
run_exp 1 lastkblocks biomedclip_lastkblocks 3 --lr 1e-4 --wk_iters 1 --batch 32 --last_k 4 &
wait
echo "salora3 done"
