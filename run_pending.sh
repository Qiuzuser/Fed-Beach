#!/usr/bin/env bash
# ============================================================================
# run_pending.sh — Run 6 unrecorded benchmark methods on GPU 3/4/5/6.
#
# Methods to run (all "-" in results tables):
#   FedPGP       (alg=fedpgp,      model=biomedclip_fedpgp)
#   FAA-CLIP     (alg=faaclip,     model=biomedclip_faaclip)
#   FedTPG       (alg=fedtpg,      model=biomedclip_fedtpg)
#   FedMedCLIP   (alg=fedmedclip,  model=biomedclip_fedmedclip)
#   FedSelect    (alg=fedselect,   model=biomedclip_fedselect)
#   Surgical FT  (alg=surgicalft,  model=biomedclip_surgicalft)
#
# GPU assignment:
#   GPU 3 → ISIC:  FedPGP, FAA-CLIP, FedTPG
#   GPU 4 → ISIC:  FedMedCLIP, FedSelect, Surgical FT
#   GPU 5 → GDR:   FedPGP, FAA-CLIP, FedTPG
#   GPU 6 → GDR:   FedMedCLIP, FedSelect, Surgical FT
#
# Features:
#   - Early stopping: patience=30 eval-rounds (each eval = 10 training rounds)
#   - Default 300 rounds
#   - Resume: skips already-finished folds, continues interrupted ones
#   - Saves best model weights to ./CLIP/{ISIC,GDR}/
#   - Draws loss/accuracy curves via tools/plot_curves.py
#   - Refreshes results_isic.md / results_gdr.md after each method completes
#
# Usage:
#   nohup bash run_pending.sh > ./CLIP/logs_pending/_master.log 2>&1 &
# ============================================================================

set -euo pipefail

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# ── Common settings ──────────────────────────────────────────────────────────
SEED=0
ITERS=300
PATIENCE=30          # eval rounds without improvement → early stop
ROOT_DIR=/public/qky/datasets/
PYTHON=/root/miniconda3/envs/qkyfedllm/bin/python3

ISIC_DATASET=fed_isic2019
ISIC_SAVE=./CLIP/ISIC/
ISIC_LOG=./CLIP/ISIC/logs/

GDR_DATASET=fed_gdr
GDR_SAVE=./CLIP/GDR/
GDR_LOG=./CLIP/GDR/logs/

mkdir -p "$ISIC_SAVE" "$ISIC_LOG" "$GDR_SAVE" "$GDR_LOG" ./CLIP/logs_pending/

# ── Lock-based table refresh (prevents simultaneous write races) ──────────────
refresh() {
    local md_out=$1 html_out=$2 save_dir=$3 title=$4
    local lock="${save_dir}.aggregate_lock"
    while ! mkdir "$lock" 2>/dev/null; do sleep 0.3; done
    $PYTHON tools/aggregate_results.py \
        --save_dir "$save_dir" --seed $SEED \
        --md_out  "$md_out"   --html_out "$html_out" \
        --title   "$title"    > /dev/null 2>&1 || true
    rmdir "$lock" 2>/dev/null || true
}

# ── Run a single (method, fold) experiment ───────────────────────────────────
# Skips if result file already exists (resume-safe).
run_one() {
    local GPU=$1 DATASET=$2 SAVE=$3 LOG=$4 TAG=$5 ALG=$6 MODEL=$7 UNSEEN=$8
    shift 8
    local logfile="${LOG}${TAG}_unseen${UNSEEN}.log"
    local result="${SAVE}${ALG}_${MODEL}_unseen${UNSEEN}_seed${SEED}_result.txt"

    if [ -f "$result" ]; then
        echo "[$(date '+%T')] [GPU $GPU] SKIP   $TAG unseen=$UNSEEN (result exists)"
        return 0
    fi

    echo "[$(date '+%T')] [GPU $GPU] START  $TAG unseen=$UNSEEN"
    CUDA_VISIBLE_DEVICES=$GPU $PYTHON main_leave_one_out.py \
        --dataset   "$DATASET" \
        --root_dir  "$ROOT_DIR" \
        --save_path "$SAVE" \
        --seed      $SEED \
        --device    cuda \
        --iters     $ITERS \
        --patience  $PATIENCE \
        --resume \
        --alg       "$ALG" \
        --model     "$MODEL" \
        --unseen_client_id "$UNSEEN" \
        "$@" \
        > "$logfile" 2>&1
    local rc=$?

    if [ $rc -eq 0 ]; then
        echo "[$(date '+%T')] [GPU $GPU] DONE   $TAG unseen=$UNSEEN"
        [ -f "$result" ] && cat "$result" | sed 's/^/    /'
    else
        echo "[$(date '+%T')] [GPU $GPU] FAIL   $TAG unseen=$UNSEEN (exit=$rc, see $logfile)"
        tail -20 "$logfile" | sed 's/^/    /' || true
    fi
}

# ── Run all 6 folds, then plot curves & refresh tables ───────────────────────
run_method() {
    local GPU=$1 DATASET=$2 SAVE=$3 LOG=$4 TAG=$5 ALG=$6 MODEL=$7
    shift 7

    for u in 0 1 2 3 4 5; do
        run_one "$GPU" "$DATASET" "$SAVE" "$LOG" "$TAG" "$ALG" "$MODEL" "$u" "$@"
    done

    echo "[$(date '+%T')] Plotting curves: $TAG ($SAVE)"
    $PYTHON tools/plot_curves.py --alg "$ALG" --save_dir "$SAVE" > /dev/null 2>&1 || true

    if [[ "$SAVE" == *ISIC* ]]; then
        refresh ./results_isic.md ./results_isic.html "$SAVE" "Fed-ISIC2019 Benchmark Results"
    else
        refresh ./results_gdr.md  ./results_gdr.html  "$SAVE" "Fed-GDR Benchmark Results"
    fi
    echo "[$(date '+%T')] Tables refreshed after $TAG."
}

# ============================================================================
# GPU 3 — ISIC: FedPGP → FAA-CLIP → FedTPG
# ============================================================================
gpu3_isic() {
    # FedPGP: SGD(lr=1e-3, m=0.9, wd=5e-4); n_ctx=16, bottleneck=4, mu=1.0, temp=0.5
    run_method 3 $ISIC_DATASET $ISIC_SAVE $ISIC_LOG \
        fedpgp fedpgp biomedclip_fedpgp \
        --lr 1e-3 --wk_iters 1 --batch 32 \
        --n_ctx 16 --bottleneck 4 --fedpgp_mu 1.0 --fedpgp_temp 0.5

    # FAA-CLIP: Adam(betas=(0.9,0.98), eps=1e-6, wd=0.02) lr=5e-5
    run_method 3 $ISIC_DATASET $ISIC_SAVE $ISIC_LOG \
        faaclip faaclip biomedclip_faaclip \
        --lr 5e-5 --wk_iters 1 --batch 32

    # FedTPG: SGD(lr=0.003, m=0.9, wd=1e-5); n_ctx=4, d_ctx=1, prompt_depth=0
    run_method 3 $ISIC_DATASET $ISIC_SAVE $ISIC_LOG \
        fedtpg fedtpg biomedclip_fedtpg \
        --lr 0.003 --weight_decay 1e-5 --wk_iters 1 --batch 32 \
        --n_ctx 4 --d_ctx 1 --prompt_depth 0
}

# ============================================================================
# GPU 4 — ISIC: FedMedCLIP → FedSelect → Surgical FT
# ============================================================================
gpu4_isic() {
    # FedMedCLIP: AdamW(lr=5e-4, betas=(0.9,0.98), eps=1e-6, wd=0.02)
    run_method 4 $ISIC_DATASET $ISIC_SAVE $ISIC_LOG \
        fedmedclip fedmedclip biomedclip_fedmedclip \
        --lr 5e-4 --wk_iters 1 --batch 32

    # FedSelect: SGD lr=1e-3; la_epochs=5, prune_percent=25, prune_target=80, lth=3
    run_method 4 $ISIC_DATASET $ISIC_SAVE $ISIC_LOG \
        fedselect fedselect biomedclip_fedselect \
        --lr 1e-3 --wk_iters 1 --batch 32 \
        --la_epochs 5 --prune_percent 25 --prune_target 80 --lth_epoch_iters 3

    # Surgical FT: Adam(lr=1e-3, wd=1e-4); tune_option=last_n, n_blocks=4
    run_method 4 $ISIC_DATASET $ISIC_SAVE $ISIC_LOG \
        surgicalft surgicalft biomedclip_surgicalft \
        --lr 1e-3 --weight_decay 1e-4 --wk_iters 1 --batch 32 \
        --tune_option last_n --n_blocks 4 --auto_tune none
}

# ============================================================================
# GPU 5 — GDR: FedPGP → FAA-CLIP → FedTPG
# ============================================================================
gpu5_gdr() {
    run_method 5 $GDR_DATASET $GDR_SAVE $GDR_LOG \
        fedpgp fedpgp biomedclip_fedpgp \
        --lr 1e-3 --wk_iters 1 --batch 32 \
        --n_ctx 16 --bottleneck 4 --fedpgp_mu 1.0 --fedpgp_temp 0.5

    run_method 5 $GDR_DATASET $GDR_SAVE $GDR_LOG \
        faaclip faaclip biomedclip_faaclip \
        --lr 5e-5 --wk_iters 1 --batch 32

    run_method 5 $GDR_DATASET $GDR_SAVE $GDR_LOG \
        fedtpg fedtpg biomedclip_fedtpg \
        --lr 0.003 --weight_decay 1e-5 --wk_iters 1 --batch 32 \
        --n_ctx 4 --d_ctx 1 --prompt_depth 0
}

# ============================================================================
# GPU 6 — GDR: FedMedCLIP → FedSelect → Surgical FT
# ============================================================================
gpu6_gdr() {
    run_method 6 $GDR_DATASET $GDR_SAVE $GDR_LOG \
        fedmedclip fedmedclip biomedclip_fedmedclip \
        --lr 5e-4 --wk_iters 1 --batch 32

    run_method 6 $GDR_DATASET $GDR_SAVE $GDR_LOG \
        fedselect fedselect biomedclip_fedselect \
        --lr 1e-3 --wk_iters 1 --batch 32 \
        --la_epochs 5 --prune_percent 25 --prune_target 80 --lth_epoch_iters 3

    run_method 6 $GDR_DATASET $GDR_SAVE $GDR_LOG \
        surgicalft surgicalft biomedclip_surgicalft \
        --lr 1e-3 --weight_decay 1e-4 --wk_iters 1 --batch 32 \
        --tune_option last_n --n_blocks 4 --auto_tune none
}

# ============================================================================
# Launch
# ============================================================================
echo "========================================================================"
echo " Pending benchmark methods — 6 methods × 6 folds × 2 datasets = 72 runs"
echo "  iters=$ITERS  patience=$PATIENCE (eval every 10 rounds)  resume=yes"
echo "  GPU 3: ISIC  FedPGP, FAA-CLIP, FedTPG"
echo "  GPU 4: ISIC  FedMedCLIP, FedSelect, Surgical FT"
echo "  GPU 5: GDR   FedPGP, FAA-CLIP, FedTPG"
echo "  GPU 6: GDR   FedMedCLIP, FedSelect, Surgical FT"
echo "  Weights → ./CLIP/{ISIC,GDR}/"
echo "  Live tables: results_isic.md / results_gdr.md"
echo "========================================================================"
echo ""

# Baseline table snapshot before starting
refresh ./results_isic.md ./results_isic.html "$ISIC_SAVE" "Fed-ISIC2019 Benchmark Results"
refresh ./results_gdr.md  ./results_gdr.html  "$GDR_SAVE"  "Fed-GDR Benchmark Results"

gpu3_isic &  P3=$!
gpu4_isic &  P4=$!
gpu5_gdr  &  P5=$!
gpu6_gdr  &  P6=$!

wait $P3 $P4 $P5 $P6

# Final table refresh
refresh ./results_isic.md ./results_isic.html "$ISIC_SAVE" "Fed-ISIC2019 Benchmark Results"
refresh ./results_gdr.md  ./results_gdr.html  "$GDR_SAVE"  "Fed-GDR Benchmark Results"

echo ""
echo "========================================================================"
echo " All 72 runs completed!"
echo " results_isic.md / results_gdr.md updated."
echo "========================================================================"
