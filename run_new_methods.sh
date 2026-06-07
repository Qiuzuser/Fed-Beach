#!/usr/bin/env bash
# ============================================================================
# run_new_methods.sh — Run new federated methods on Fed-ISIC2019 & Fed-GDR.
#
# Methods (7 total):
#   FedPGP           (alg=fedpgp,           model=biomedclip_fedpgp)
#   FAA-CLIP         (alg=faaclip,          model=biomedclip_faaclip)
#   FedMedCLIP       (alg=fedmedclip,       model=biomedclip_fedmedclip)
#   FedMedCLIP-Full  (alg=fedmedclip_full,  model=biomedclip_fedmedclip_full)
#   FedSelect        (alg=fedselect,        model=biomedclip_fedselect)
#   Surgical FT      (alg=surgicalft,       model=biomedclip_surgicalft)
#   FedTPG           (alg=fedtpg,           model=biomedclip_fedtpg)
#
# GPU assignment (4 GPUs):
#   GPU 0 → ISIC:  FedPGP, FAA-CLIP, FedTPG
#   GPU 1 → ISIC:  FedSelect, Surgical FT, FedMedCLIP, FedMedCLIP-Full
#   GPU 2 → GDR:   FedPGP, FAA-CLIP, FedTPG
#   GPU 3 → GDR:   FedSelect, Surgical FT, FedMedCLIP, FedMedCLIP-Full
#
# Settings: 300 rounds, patience=30 (300 rounds no-improve → early stop),
#           resume from last checkpoint, weights saved, loss curves plotted.
#
# Usage:
#   nohup bash run_new_methods.sh > ./CLIP/logs_new/_master.log 2>&1 &
# ============================================================================

set -euo pipefail

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# ── Common settings ──────────────────────────────────────────────────────────
SEED=0
ITERS=300
PATIENCE=30          # eval rounds without improvement → stop (each eval = 10 training rounds)
ROOT_DIR=/public/qky/datasets/
PYTHON=/root/miniconda3/envs/qkyfedllm/bin/python3

ISIC_DATASET=fed_isic2019
ISIC_SAVE=./CLIP/ISIC/
ISIC_LOG=./CLIP/ISIC/logs/

GDR_DATASET=fed_gdr
GDR_SAVE=./CLIP/GDR/
GDR_LOG=./CLIP/GDR/logs/

mkdir -p "$ISIC_SAVE" "$ISIC_LOG" "$GDR_SAVE" "$GDR_LOG" ./CLIP/logs_new/

# ── Lock-based refresh (prevents race when two GPUs finish simultaneously) ───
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

# ── Run one (method, fold) experiment ────────────────────────────────────────
run_one() {
    local GPU=$1 DATASET=$2 SAVE=$3 LOG=$4 TAG=$5 ALG=$6 MODEL=$7 UNSEEN=$8
    shift 8
    local logfile="${LOG}${TAG}_unseen${UNSEEN}.log"
    local result="${SAVE}${ALG}_${MODEL}_unseen${UNSEEN}_seed${SEED}_result.txt"

    # Skip if already finished (resume mode: result file exists)
    if [ -f "$result" ]; then
        echo "[$(date '+%T')] [GPU $GPU] SKIP   $TAG unseen=$UNSEEN (result exists)"
        return 0
    fi

    echo "[$(date '+%T')] [GPU $GPU] START  $TAG unseen=$UNSEEN"
    CUDA_VISIBLE_DEVICES=$GPU $PYTHON main_leave_one_out.py \
        --dataset  "$DATASET" \
        --root_dir "$ROOT_DIR" \
        --save_path "$SAVE" \
        --seed $SEED \
        --device cuda \
        --iters $ITERS \
        --patience $PATIENCE \
        --resume \
        --alg   "$ALG" \
        --model "$MODEL" \
        --unseen_client_id "$UNSEEN" \
        "$@" \
        > "$logfile" 2>&1
    local rc=$?

    if [ $rc -eq 0 ]; then
        echo "[$(date '+%T')] [GPU $GPU] DONE   $TAG unseen=$UNSEEN"
        [ -f "$result" ] && cat "$result" | sed 's/^/    /'
    else
        echo "[$(date '+%T')] [GPU $GPU] FAIL   $TAG unseen=$UNSEEN (exit=$rc)"
        tail -20 "$logfile" | sed 's/^/    /'
    fi
}

# ── Run all 6 folds, then draw curves + refresh tables ───────────────────────
run_method() {
    local GPU=$1 DATASET=$2 SAVE=$3 LOG=$4 TAG=$5 ALG=$6 MODEL=$7
    shift 7

    for u in 0 1 2 3 4 5; do
        run_one "$GPU" "$DATASET" "$SAVE" "$LOG" "$TAG" "$ALG" "$MODEL" "$u" "$@"
    done

    # ── Per-method loss / accuracy curves (all 6 folds in one figure) ────────
    echo "[$(date '+%T')] Plotting curves: $TAG ($SAVE)"
    $PYTHON tools/plot_curves.py --alg "$ALG" --save_dir "$SAVE" > /dev/null 2>&1 || true

    # ── Refresh result tables ─────────────────────────────────────────────────
    if [[ "$SAVE" == *ISIC* ]]; then
        refresh ./results_isic.md ./results_isic.html "$SAVE" "Fed-ISIC2019 Benchmark Results"
    else
        refresh ./results_gdr.md  ./results_gdr.html  "$SAVE" "Fed-GDR Benchmark Results"
    fi
    echo "[$(date '+%T')] Tables refreshed after $TAG."
}

# ============================================================================
# GPU 0 — ISIC: FedPGP  →  FAA-CLIP
# ============================================================================
gpu0_isic() {
    # FedPGP: SGD(m=0.9, wd=5e-4) lr=1e-3; n_ctx=16, bottleneck=4, mu=1.0, temp=0.5
    run_method 0 $ISIC_DATASET $ISIC_SAVE $ISIC_LOG \
        fedpgp fedpgp biomedclip_fedpgp \
        --lr 1e-3 --wk_iters 1 --batch 32 \
        --n_ctx 16 --bottleneck 4 --fedpgp_mu 1.0 --fedpgp_temp 0.5

    # FAA-CLIP: Adam(betas=(0.9,0.98), eps=1e-6, wd=0.02) lr=5e-5  [hardcoded in alg]
    run_method 0 $ISIC_DATASET $ISIC_SAVE $ISIC_LOG \
        faaclip faaclip biomedclip_faaclip \
        --lr 5e-5 --wk_iters 1 --batch 32

    # FedTPG: SGD(m=0.9, wd=1e-5) lr=0.003; n_ctx=4, d_ctx=1, prompt_depth=0
    run_method 0 $ISIC_DATASET $ISIC_SAVE $ISIC_LOG \
        fedtpg fedtpg biomedclip_fedtpg \
        --lr 0.003 --weight_decay 1e-5 --wk_iters 1 --batch 32 \
        --n_ctx 4 --d_ctx 1 --prompt_depth 0
}

# ============================================================================
# GPU 1 — ISIC: FedSelect  →  Surgical FT
# ============================================================================
gpu1_isic() {
    # FedSelect: SGD lr=1e-3; la_epochs=5, prune_percent=25, prune_target=80, lth=3
    run_method 1 $ISIC_DATASET $ISIC_SAVE $ISIC_LOG \
        fedselect fedselect biomedclip_fedselect \
        --lr 1e-3 --wk_iters 1 --batch 32 \
        --la_epochs 5 --prune_percent 25 --prune_target 80 --lth_epoch_iters 3

    # Surgical FT: Adam lr=1e-3 wd=1e-4; tune_option=last_n, n_blocks=4, auto_tune=none
    run_method 1 $ISIC_DATASET $ISIC_SAVE $ISIC_LOG \
        surgicalft surgicalft biomedclip_surgicalft \
        --lr 1e-3 --weight_decay 1e-4 --wk_iters 1 --batch 32 \
        --tune_option last_n --n_blocks 4 --auto_tune none

    # FedMedCLIP: AdamW(betas=(0.9,0.98), eps=1e-6, wd=0.02) lr=5e-4
    # InstanceNorm1d + ReLU6 fea_attn, CE loss only (no LMMD/adv)
    run_method 1 $ISIC_DATASET $ISIC_SAVE $ISIC_LOG \
        fedmedclip fedmedclip biomedclip_fedmedclip \
        --lr 5e-4 --wk_iters 1 --batch 32

    # FedMedCLIP-Full: FAM + private MaskedMLP + KL regularisation + ensemble inference
    # Joint AdamW: FAM lr=5e-4, LocalMLP lr=1e-4; L_contr + L_MLP + 0.04*L_sim
    run_method 1 $ISIC_DATASET $ISIC_SAVE $ISIC_LOG \
        fedmedclip_full fedmedclip_full biomedclip_fedmedclip_full \
        --lr 5e-4 --lr_mlp 1e-4 --wk_iters 1 --batch 32
}

# ============================================================================
# GPU 2 — GDR: FedPGP  →  FAA-CLIP
# ============================================================================
gpu2_gdr() {
    run_method 2 $GDR_DATASET $GDR_SAVE $GDR_LOG \
        fedpgp fedpgp biomedclip_fedpgp \
        --lr 1e-3 --wk_iters 1 --batch 32 \
        --n_ctx 16 --bottleneck 4 --fedpgp_mu 1.0 --fedpgp_temp 0.5

    run_method 2 $GDR_DATASET $GDR_SAVE $GDR_LOG \
        faaclip faaclip biomedclip_faaclip \
        --lr 5e-5 --wk_iters 1 --batch 32

    # FedTPG: SGD(m=0.9, wd=1e-5) lr=0.003; n_ctx=4, d_ctx=1, prompt_depth=0
    run_method 2 $GDR_DATASET $GDR_SAVE $GDR_LOG \
        fedtpg fedtpg biomedclip_fedtpg \
        --lr 0.003 --weight_decay 1e-5 --wk_iters 1 --batch 32 \
        --n_ctx 4 --d_ctx 1 --prompt_depth 0
}

# ============================================================================
# GPU 3 — GDR: FedSelect  →  Surgical FT
# ============================================================================
gpu3_gdr() {
    run_method 3 $GDR_DATASET $GDR_SAVE $GDR_LOG \
        fedselect fedselect biomedclip_fedselect \
        --lr 1e-3 --wk_iters 1 --batch 32 \
        --la_epochs 5 --prune_percent 25 --prune_target 80 --lth_epoch_iters 3

    run_method 3 $GDR_DATASET $GDR_SAVE $GDR_LOG \
        surgicalft surgicalft biomedclip_surgicalft \
        --lr 1e-3 --weight_decay 1e-4 --wk_iters 1 --batch 32 \
        --tune_option last_n --n_blocks 4 --auto_tune none

    # FedMedCLIP
    run_method 3 $GDR_DATASET $GDR_SAVE $GDR_LOG \
        fedmedclip fedmedclip biomedclip_fedmedclip \
        --lr 5e-4 --wk_iters 1 --batch 32

    # FedMedCLIP-Full
    run_method 3 $GDR_DATASET $GDR_SAVE $GDR_LOG \
        fedmedclip_full fedmedclip_full biomedclip_fedmedclip_full \
        --lr 5e-4 --lr_mlp 1e-4 --wk_iters 1 --batch 32
}

# ============================================================================
# Launch
# ============================================================================
echo "========================================================================"
echo " New methods benchmark — 7 methods × 6 folds × 2 datasets = 84 runs"
echo "  iters=$ITERS  patience=$PATIENCE  resume=yes  seed=$SEED"
echo "  GPU 0: ISIC  FedPGP, FAA-CLIP, FedTPG"
echo "  GPU 1: ISIC  FedSelect, Surgical FT, FedMedCLIP, FedMedCLIP-Full"
echo "  GPU 2: GDR   FedPGP, FAA-CLIP, FedTPG"
echo "  GPU 3: GDR   FedSelect, Surgical FT, FedMedCLIP, FedMedCLIP-Full"
echo "  Live tables: results_isic.md / results_gdr.md"
echo "========================================================================"
echo ""

# Initialize tables with current state
refresh ./results_isic.md ./results_isic.html "$ISIC_SAVE" "Fed-ISIC2019 Benchmark Results"
refresh ./results_gdr.md  ./results_gdr.html  "$GDR_SAVE"  "Fed-GDR Benchmark Results"

gpu0_isic &  P0=$!
gpu1_isic &  P1=$!
gpu2_gdr  &  P2=$!
gpu3_gdr  &  P3=$!

wait $P0 $P1 $P2 $P3

# Final refresh
refresh ./results_isic.md ./results_isic.html "$ISIC_SAVE" "Fed-ISIC2019 Benchmark Results"
refresh ./results_gdr.md  ./results_gdr.html  "$GDR_SAVE"  "Fed-GDR Benchmark Results"

echo ""
echo "========================================================================"
echo " All experiments completed!"
echo " results_isic.md / results_gdr.md updated."
echo "========================================================================"
