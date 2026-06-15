#!/bin/bash
set -e
cd /public/qky/fed/PersonalizedFL

PYTHON=/root/miniconda3/envs/qkyfedllm/bin/python
SEED=0
ITERS=300
PATIENCE=20
WK_ITERS=1

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

run_exp() {
    local gpu=$1 dataset=$2 save_path=$3 alg=$4 model=$5 unseen=$6
    shift 6
    local extra_args="$@"
    local log_dir="${save_path}logs"
    mkdir -p "$log_dir"
    local logfile="${log_dir}/${alg}_unseen${unseen}.log"

    echo "[GPU $gpu] Starting $alg $dataset unseen=$unseen"
    CUDA_VISIBLE_DEVICES=$gpu $PYTHON -u main_leave_one_out.py \
        --dataset $dataset --root_dir /public/qky/datasets/ \
        --save_path $save_path --seed $SEED --device cuda \
        --iters $ITERS --wk_iters $WK_ITERS \
        --patience $PATIENCE --resume \
        --alg $alg --model $model \
        --unseen_client_id $unseen \
        $extra_args > "$logfile" 2>&1
    echo "[GPU $gpu] Done $alg $dataset unseen=$unseen"
}

# GPU 0: FedPGP on ISIC (6 folds)
gpu0() {
    for unseen in 0 1 2 3 4 5; do
        run_exp 0 fed_isic2019 ./CLIP/ISIC/ fedpgp biomedclip_fedpgp $unseen --lr 1e-3 --batch 32 --n_ctx 16
    done
}

# GPU 1: FedPGP on GDR (6 folds)
gpu1() {
    for unseen in 0 1 2 3 4 5; do
        run_exp 1 fed_gdr ./CLIP/GDR/ fedpgp biomedclip_fedpgp $unseen --lr 1e-3 --batch 32 --n_ctx 16
    done
}

echo "=========================================="
echo "FedPGP Re-run: 2 datasets × 6 folds = 12 experiments"
echo "  iters=$ITERS  wk_iters=$WK_ITERS  patience=$PATIENCE"
echo "  GPU 0: ISIC, GPU 1: GDR"
echo "=========================================="

gpu0 &
gpu1 &
wait

echo "All FedPGP experiments completed!"
$PYTHON tools/aggregate_results.py --save_dir ./CLIP/ISIC/ --md_out results_isic.md --html_out results_isic.html
$PYTHON tools/aggregate_results.py --save_dir ./CLIP/GDR/ --md_out results_gdr.md --html_out results_gdr.html
$PYTHON tools/plot_curves.py --all --save_dir ./CLIP/ISIC/
$PYTHON tools/plot_curves.py --all --save_dir ./CLIP/GDR/
echo "Results and curves updated."
