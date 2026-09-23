#!/bin/bash
# Fed-ISIC2019: one entry for the full benchmark and individual reruns.
set -euo pipefail
cd "$(dirname "$0")"

usage() {
    echo "Usage: bash ${0##*/} [GPU_IDS] [all|extended|METHOD] [all|UNSEEN_CLIENT]"
    echo "Defaults: GPU_IDS=CUDA_VISIBLE_DEVICES (or 0), METHOD=all, UNSEEN_CLIENT=all."
    echo "all: 14 main-table methods; extended: also run the 11 additional methods."
    echo "Methods: zeroshot fedavg promptfl fedpgp fedtpg fedclip fedmedclip faaclip"
    echo "         fedavglora fedsalora ffalora lastkblocks fedselect surgicalft"
    echo "Additional: fedotp fedapt clipadapter facmic lppp bitfit fedmedclip_fam_only fedpego fedavglora_r16 tripclip clipast"
    echo "fedmedclip is the complete method; fedmedclip_full is a compatibility alias."
    echo "TRIP: TRIP_EXPERTS=4, TRIP_N_CTX=4; use 8 and 32 for the official script budget."
    echo "Environment: CLIP_PYTHON, CLIP_DATA_ROOT, CLIP_SAVE_DIR, CLIP_SEED."
    echo "One serial queue per GPU; different GPUs run different method/fold tasks."
    echo "Protocol: 200 rounds, 1 local epoch, batch 32, eval 5, patience 8, minimum 50 rounds."
}
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then usage; exit 0; fi
if (( $# > 3 )); then usage >&2; exit 2; fi

GPU_IDS=${1:-${CUDA_VISIBLE_DEVICES:-0}}
METHOD=${2:-all}
UNSEEN=${3:-all}
PYTHON=${CLIP_PYTHON:-python}
ROOT_DIR=${CLIP_DATA_ROOT:-/data/zlh/databases/}
ROOT_DIR="${ROOT_DIR%/}/"
SAVE_PATH=${CLIP_SAVE_DIR:-./CLIP_v3/ISIC/}
SEED=${CLIP_SEED:-0}
DATASET=fed_isic2019
N_FOLDS=6
LORA_LR=2e-2
LORA_ALPHA=16.0
FFA_LR=2e-2
TPG_LR=3e-3
TPG_CTX=4
TPG_WD=1e-5
APT_CTX=16
OT_ITERS=100

export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}

# Preserve method-specific settings; optimizers are defined by each algorithm.
configure_method() {
    EXTRA=()
    case "$1" in
        zeroshot) MODEL=biomedclip_zeroshot; LR=0 ;;
        fedavg) MODEL=biomedclip; LR=1e-4; EXTRA=(--weight_decay 0.05 --record_details --checkpoint_every 10) ;;
        promptfl)
            MODEL=biomedclip_prompt; LR=1e-3
            EXTRA=(--n_ctx 16 --weight_decay 5e-4 --prompt_warmup_lr 1e-5
                   --checkpoint_every 10 --record_details) ;;
        tripclip)
            MODEL=biomedclip_trip; LR=5e-4
            EXTRA=(--n_ctx "${TRIP_N_CTX:-4}" --trip_experts "${TRIP_EXPERTS:-4}"
                   --weight_decay 0.01 --trip_gamma 0.8 --trip_anchor 1.0
                   --trip_capacity_train 1.0 --trip_capacity_infer 2.0
                   --checkpoint_every 10 --record_details) ;;
        fedpgp)
            MODEL=biomedclip_fedpgp; LR=1e-3
            EXTRA=(--n_ctx 16 --bottleneck 4 --fedpgp_mu 1.0 --fedpgp_temp 0.5) ;;
        fedtpg)
            MODEL=biomedclip_fedtpg; LR=$TPG_LR
            EXTRA=(--n_ctx "$TPG_CTX" --d_ctx 1 --prompt_depth 0 --weight_decay "$TPG_WD") ;;
        fedclip) MODEL=biomedclip_fedclip; LR=5e-5 ;;
        fedmedclip|fedmedclip_fam_only)
            MODEL=biomedclip_fedmedclip; LR=5e-4
            EXTRA=(--lr_mlp 1e-4 --weight_decay 0.02 --fedmedclip_gamma 0.97
                   --record_details --checkpoint_every 10) ;;
        faaclip) MODEL=biomedclip_faaclip; LR=5e-5 ;;
        fedavglora|fedavglora_r16)
            MODEL=biomedclip_lora; LR=2e-4
            local lora_rank=2
            if [[ "$1" == fedavglora_r16 ]]; then lora_rank=16; fi
            EXTRA=(--lora_r "$lora_rank" --lora_alpha 1.0 --lora_dropout 0.25
                   --weight_decay 0.01 --lora_eta_min 1e-6
                   --checkpoint_every 10 --record_details) ;;
        fedpego)
            MODEL=biomedclip_pego; LR=5e-4
            EXTRA=(--lora_r 4 --pego_groups 4 --pego_lambda 1e-3
                   --lora_alpha 4 --lora_dropout 0 --weight_decay 0
                   --checkpoint_every 10 --record_details) ;;
        fedsalora)
            MODEL=biomedclip_lora; LR=$LORA_LR
            EXTRA=(--lora_r 8 --lora_alpha "$LORA_ALPHA" --lora_dropout 0.05
                   --weight_decay 0 --checkpoint_every 10 --record_details) ;;
        ffalora)
            MODEL=biomedclip_ffalora; LR=$FFA_LR
            EXTRA=(--lora_r 8 --lora_alpha 8.0) ;;
        lastkblocks)
            MODEL=biomedclip_lastkblocks; LR=1e-2
            EXTRA=(--sel_layers 1 --sel_balance 10 --sel_gap 1 --sel_batch -1
                   --weight_decay 0 --checkpoint_every 10 --record_details) ;;
        fedselect)
            MODEL=biomedclip_fedselect; LR=5e-2
            EXTRA=(--la_epochs 1 --prune_percent 25 --prune_target 80 --lth_epoch_iters 3
                   --weight_decay 0 --checkpoint_every 10 --record_details) ;;
        clipast)
            MODEL=biomedclip_ast; LR=2e-5
            EXTRA=(--weight_decay 0.01 --ast_top_k 6 --ast_search_epochs 1
                   --ast_image_weight 1 --ast_text_weight 1 --ast_logit_weight 1
                   --checkpoint_every 10 --record_details) ;;
        surgicalft)
            MODEL=biomedclip_surgicalft; LR=1e-3
            EXTRA=(--weight_decay 1e-4 --tune_option last_n --n_blocks 4 --auto_tune none) ;;
        fedotp)
            MODEL=biomedclip_otp; LR=1e-3
            EXTRA=(--n_ctx 16 --ot_eps 0.1 --ot_iters "$OT_ITERS") ;;
        fedapt) MODEL=biomedclip_apt; LR=1e-2; EXTRA=(--n_ctx "$APT_CTX") ;;
        clipadapter)
            MODEL=biomedclip_adapter; LR=1e-5
            EXTRA=(--adapter_ratio 0.2 --adapter_reduction 4 --weight_decay 5e-4
                   --checkpoint_every 10 --record_details) ;;
        facmic) MODEL=biomedclip_facmic; LR=5e-5 ;;
        lppp) MODEL=biomedclip_lppp; LR=1e-3 ;; # Algorithm computes its own LR.
        bitfit) MODEL=biomedclip_bitfit; LR=1e-3 ;;
        fedmedclip_full)
            MODEL=biomedclip_fedmedclip_full; LR=5e-4
            EXTRA=(--lr_mlp 1e-4 --weight_decay 0.02 --fedmedclip_gamma 0.97
                   --record_details --checkpoint_every 10) ;;
        *) echo "Unknown CLIP method: $1 (see --help)" >&2; return 2 ;;
    esac
}

METHODS=(zeroshot fedavg promptfl fedpgp fedtpg fedclip fedmedclip faaclip
         fedavglora fedsalora ffalora lastkblocks fedselect surgicalft)
case "$METHOD" in
    all) ;;
    extended) METHODS+=(fedotp fedapt clipadapter facmic lppp bitfit fedmedclip_fam_only fedpego fedavglora_r16 tripclip clipast) ;;
    *) configure_method "$METHOD"; METHODS=("$METHOD") ;;
esac
FOLDS=()
if [[ "$UNSEEN" == all ]]; then
    for ((fold=0; fold<N_FOLDS; fold++)); do FOLDS+=("$fold"); done
elif [[ "$UNSEEN" =~ ^[0-9]$ ]] && (( UNSEEN < N_FOLDS )); then
    FOLDS=("$UNSEEN")
else
    echo "UNSEEN_CLIENT must be all or 0..$((N_FOLDS - 1))." >&2; exit 2
fi
if [[ ! "$GPU_IDS" =~ ^([0-9]+|GPU-[[:alnum:]-]+|MIG-[[:alnum:]/-]+)(,([0-9]+|GPU-[[:alnum:]-]+|MIG-[[:alnum:]/-]+))*$ ]]; then
    echo "GPU_IDS must be comma-separated CUDA device IDs or UUIDs." >&2; exit 2
fi
IFS=, read -r -a GPUS <<< "$GPU_IDS"
declare -A SEEN_GPUS=()
for gpu in "${GPUS[@]}"; do
    if [[ -n "${SEEN_GPUS[$gpu]:-}" ]]; then
        echo "Repeated GPU ID: $gpu" >&2; exit 2
    fi
    SEEN_GPUS[$gpu]=1
done
command -v "$PYTHON" >/dev/null || { echo "Python executable not found: $PYTHON" >&2; exit 2; }
LOG_DIR="${SAVE_PATH%/}/logs"
mkdir -p "$LOG_DIR"

run_one() {
    local gpu=$1 alg=$2 fold=$3
    local log="${LOG_DIR}/${alg}_unseen${fold}_seed${SEED}.log"
    configure_method "$alg"
    echo "[GPU $gpu] START $alg unseen=$fold; log=$log"
    # Zero-shot is reduced to a single evaluation inside main_leave_one_out.py.
    if CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" -u main_leave_one_out.py \
        --dataset "$DATASET" --root_dir "$ROOT_DIR" --save_path "$SAVE_PATH" \
        --seed "$SEED" --device cuda --alg "$alg" --model "$MODEL" \
        --unseen_client_id "$fold" --iters 200 --wk_iters 1 --batch 32 \
        --eval_every 5 --patience 8 --min_train_rounds 50 --min_delta 0.001 \
        --lr "$LR" "${EXTRA[@]}" --resume >> "$log" 2>&1; then
        echo "[GPU $gpu] DONE $alg unseen=$fold"
    else
        echo "[GPU $gpu] FAILED $alg unseen=$fold; see $log" >&2
        return 1
    fi
}

# Assign every (method, fold) exactly once, with no overlap on a given GPU.
run_queue() {
    local slot=$1 index=0 failures=0 alg fold
    for alg in "${METHODS[@]}"; do
        for fold in "${FOLDS[@]}"; do
            if (( index % ${#GPUS[@]} == slot )); then
                run_one "${GPUS[$slot]}" "$alg" "$fold" || failures=1
            fi
            index=$((index + 1))
        done
    done
    return "$failures"
}
echo "$DATASET: ${#METHODS[@]} methods x ${#FOLDS[@]} folds; GPUs=$GPU_IDS; save=$SAVE_PATH"
PIDS=()
for ((slot=0; slot<${#GPUS[@]}; slot++)); do
    run_queue "$slot" &
    PIDS+=("$!")
done
FAILED=0
for pid in "${PIDS[@]}"; do
    wait "$pid" || FAILED=1
done
if (( FAILED )); then
    echo "Some experiments failed. Rerun the same command to resume; logs: $LOG_DIR" >&2
    exit 1
fi
# Include existing supplementary results when refreshing the dataset table.
"$PYTHON" tools/aggregate_results.py --save_dir "$SAVE_PATH" --seed "$SEED" --include_extra \
    --md_out "${SAVE_PATH%/}/results.md" --html_out "${SAVE_PATH%/}/results.html" \
    --title "$DATASET benchmark" --folds "$N_FOLDS"
echo "Selected experiments completed. Results: ${SAVE_PATH%/}/results.md"
