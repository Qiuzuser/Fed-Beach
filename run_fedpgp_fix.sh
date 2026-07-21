#!/bin/bash
# Re-run FedPGP on ISIC (GPU 5) and GDR (GPU 6) with fixed implementation:
#   - bottleneck=8 (paper default)
#   - server model uses aggregated U/V (not zeroed out)
# Early stopping: patience=3

set -e

cd /public/qky/fed/PersonalizedFL

PYTHON=/root/miniconda3/envs/qkyfedllm/bin/python
SEED=0
ITERS=300
PATIENCE=3

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

run_fedpgp() {
    local gpu=$1 dataset=$2 save_path=$3 unseen=$4 n_clients=$5
    local logfile="${save_path}/logs/fedpgp_unseen${unseen}.log"
    mkdir -p "${save_path}/logs"

    echo "[GPU $gpu] Starting fedpgp $dataset unseen=$unseen" | tee -a "${save_path}/logs/run_fedpgp_fix_master.log"
    CUDA_VISIBLE_DEVICES=$gpu $PYTHON -u main_leave_one_out.py \
        --dataset $dataset --root_dir /public/qky/datasets/ \
        --save_path $save_path --seed $SEED --device cuda \
        --iters $ITERS --wk_iters 1 --patience $PATIENCE \
        --alg fedpgp --model biomedclip_fedpgp \
        --unseen_client_id $unseen \
        --lr 1e-3 --batch 32 --n_ctx 16 > "$logfile" 2>&1
    echo "[GPU $gpu] Done fedpgp $dataset unseen=$unseen" | tee -a "${save_path}/logs/run_fedpgp_fix_master.log"
}

# ISIC: 6 folds on GPU 5
run_isic() {
    for unseen in 0 1 2 3 4 5; do
        run_fedpgp 5 fed_isic2019 ./CLIP/ISIC/ $unseen 6
    done
}

# GDR: 6 folds on GPU 6
run_gdr() {
    for unseen in 0 1 2 3 4 5; do
        run_fedpgp 6 fed_gdr ./CLIP/GDR/ $unseen 6
    done
}

echo "==========================================" | tee ./CLIP/ISIC/logs/run_fedpgp_fix_master.log | tee ./CLIP/GDR/logs/run_fedpgp_fix_master.log
echo "FedPGP FIXED: bottleneck=8, server uses U_avg/V_avg" | tee -a ./CLIP/ISIC/logs/run_fedpgp_fix_master.log | tee -a ./CLIP/GDR/logs/run_fedpgp_fix_master.log
echo "  patience=$PATIENCE, GPU 5 (ISIC), GPU 6 (GDR)" | tee -a ./CLIP/ISIC/logs/run_fedpgp_fix_master.log | tee -a ./CLIP/GDR/logs/run_fedpgp_fix_master.log
echo "==========================================" | tee -a ./CLIP/ISIC/logs/run_fedpgp_fix_master.log | tee -a ./CLIP/GDR/logs/run_fedpgp_fix_master.log

run_isic &
run_gdr &

wait
echo "All FedPGP experiments completed!"

# Aggregate
$PYTHON tools/aggregate_results.py --save_dir ./CLIP/ISIC/ --md_out results_isic.md --html_out results_isic.html
$PYTHON tools/aggregate_results.py --save_dir ./CLIP/GDR/ --md_out results_gdr.md --html_out results_gdr.html

echo "Results refreshed."
