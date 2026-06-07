#!/usr/bin/env bash
# Re-run FedPGP with fixed server model (U,V zeroed after each communication).
# Uses GPU 0 for ISIC and GPU 7 for GDR in parallel.

set -euo pipefail
cd "$(dirname "$0")"

CONDA_ENV="qkyfedllm"
RUN_PY="conda run -n $CONDA_ENV python"

ISIC_DATASET="fed_isic2019"
ISIC_SAVE="./CLIP/ISIC"
ISIC_LOG="./CLIP/logs_fedpgp_rerun"

GDR_DATASET="fed_idrid"
GDR_SAVE="./CLIP/GDR"
GDR_LOG="./CLIP/logs_fedpgp_rerun"

mkdir -p "$ISIC_LOG" "$GDR_LOG"

LOG_MASTER="$ISIC_LOG/_master_fedpgp_rerun.log"

log() { echo "[$(date '+%T')] $*" | tee -a "$LOG_MASTER"; }

run_fold() {
    local GPU=$1 DATASET=$2 SAVE=$3 LOG=$4 UNSEEN=$5
    local TAG="fedpgp_${DATASET}_unseen${UNSEEN}"
    local LOGFILE="${LOG}/fedpgp_unseen${UNSEEN}.log"
    local RESULT="${SAVE}/fedpgp_biomedclip_fedpgp_unseen${UNSEEN}_seed0_result.txt"

    if [ -f "$RESULT" ]; then
        log "[GPU $GPU] SKIP $TAG (result exists)"
        return 0
    fi

    log "[GPU $GPU] START  $TAG"
    CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1 \
        $RUN_PY main_leave_one_out.py \
            --dataset "$DATASET" \
            --save_path "$SAVE" \
            --alg fedpgp \
            --model biomedclip_fedpgp \
            --unseen_client "$UNSEEN" \
            --iters 300 \
            --wk_iters 1 \
            --batch 32 \
            --lr 1e-3 \
            --n_ctx 16 \
            --bottleneck 4 \
            --fedpgp_mu 1.0 \
            --fedpgp_temp 0.5 \
            --patience 30 \
            --save_weights \
            --plot_loss \
            --seed 0 \
            > "$LOGFILE" 2>&1

    if [ -f "$RESULT" ]; then
        METRICS=$(python3 -c "
import re, sys
txt = open('$RESULT').read()
ag = re.search(r'A_G.*?:\s*([\d.]+)', txt)
ap = re.search(r'A_P.*?:\s*([\d.]+)', txt)
au = re.search(r'A_U.*?:\s*([\d.]+)', txt)
ov = re.search(r'O.*?:\s*([\d.]+)', txt)
print(f'A_G={ag.group(1) if ag else \"?\"} A_P={ap.group(1) if ap else \"?\"} A_U={au.group(1) if au else \"?\"} O={ov.group(1) if ov else \"?\"}')
" 2>/dev/null || echo "see $RESULT")
        log "[GPU $GPU] DONE   $TAG  $METRICS"
    else
        log "[GPU $GPU] FAILED $TAG  (no result file)"
    fi
}

# ISIC on GPU 0
run_isic() {
    for UNSEEN in 0 1 2 3 4 5; do
        run_fold 0 "$ISIC_DATASET" "$ISIC_SAVE" "$ISIC_LOG" "$UNSEEN"
    done
    log "=== ISIC FedPGP complete ==="
}

# GDR on GPU 7
run_gdr() {
    for UNSEEN in 0 1 2 3 4 5; do
        run_fold 7 "$GDR_DATASET" "$GDR_SAVE" "$GDR_LOG" "$UNSEEN"
    done
    log "=== GDR FedPGP complete ==="
}

log "===== FedPGP re-run (fix: server U,V zeroed) ====="
log "GPU 0 → ISIC  |  GPU 7 → GDR"

run_isic &
PID_ISIC=$!
run_gdr &
PID_GDR=$!

wait $PID_ISIC $PID_GDR

# Refresh tables after both finish
log "Refreshing result tables..."
conda run -n $CONDA_ENV python update_results_table.py --dataset isic 2>/dev/null || true
conda run -n $CONDA_ENV python update_results_table.py --dataset gdr  2>/dev/null || true

log "===== All FedPGP re-runs done ====="
