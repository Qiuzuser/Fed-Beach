#!/bin/bash
# Fed-COVID-XR: one entry for the full benchmark and individual reruns.
set -euo pipefail
cd "$(dirname "$0")"

usage() {
    echo "Usage: bash ${0##*/} [GPU_IDS] [all|METHOD] [all|UNSEEN_CLIENT]"
    echo "Defaults: GPU_IDS=CUDA_VISIBLE_DEVICES (or 0), METHOD=all, UNSEEN_CLIENT=all."
    echo "all: 13 methods (FedAvg Full-FT + 4 families x Global/P/U)."
    echo "Methods: fedavg fedavglora fedsalora fedpego promptfl fedpgp tripclip"
    echo "         fedclip fedmedclip clipadapter lastkblocks fedselect clipast"
    echo "TRIP: TRIP_EXPERTS=4, TRIP_N_CTX=4; use 8 and 32 for the official script budget."
    echo "Environment: CLIP_PYTHON, CLIP_DATA_ROOT, CLIP_SAVE_DIR, CLIP_SEED."
    echo "Data: CLIP_COVIDXR_SPLIT_DIR; CLIP_COVIDXR_ALLOW_QU_UNIDENTIFIED=1 acknowledges QU identity limits."
    echo "CLIP_PLAN_ONLY=1 prints JSON commands without starting training."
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
SAVE_PATH=${CLIP_SAVE_DIR:-./CLIP_v3/COVIDXR_four_sources_audited/}
SEED=${CLIP_SEED:-0}
DATASET=fed_covidxr
N_FOLDS=4
LORA_LR=2e-2
LORA_ALPHA=16.0

export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}

# Preserve method-specific settings; optimizers are defined by each algorithm.
configure_method() {
    EXTRA=()
    case "$1" in
        fedavg) MODEL=biomedclip; LR=1e-4
            EXTRA=(--weight_decay 0.05 --checkpoint_every 10 --record_details) ;;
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
            EXTRA=(--n_ctx 16 --bottleneck 4 --fedpgp_mu 1.0 --fedpgp_temp 0.5
                   --checkpoint_every 10 --record_details) ;;
        fedclip) MODEL=biomedclip_fedclip; LR=5e-5
            EXTRA=(--checkpoint_every 10 --record_details) ;;
        fedmedclip)
            MODEL=biomedclip_fedmedclip; LR=5e-4
            EXTRA=(--lr_mlp 1e-4 --weight_decay 0.02 --fedmedclip_gamma 0.97
                   --record_details --checkpoint_every 10) ;;
        fedavglora)
            MODEL=biomedclip_lora; LR=2e-4
            local lora_rank=2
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
        clipadapter)
            MODEL=biomedclip_adapter; LR=1e-5
            EXTRA=(--adapter_ratio 0.2 --adapter_reduction 4 --weight_decay 5e-4
                   --checkpoint_every 10 --record_details) ;;
        *) echo "Unknown CLIP method: $1 (see --help)" >&2; return 2 ;;
    esac
}

METHODS=(fedavg fedavglora fedsalora fedpego promptfl fedpgp tripclip
         fedclip fedmedclip clipadapter lastkblocks fedselect clipast)
case "$METHOD" in
    all) ;;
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
build_command() {
    local alg=$1 fold=$2
    configure_method "$alg"
    METHOD_PATH="${SAVE_PATH%/}/${alg}"
    TASK_LOG="${METHOD_PATH}/logs/${alg}_unseen${fold}_seed${SEED}.log"
    COMMAND=("$PYTHON" -u main_leave_one_out.py
        --dataset "$DATASET" --root_dir "$ROOT_DIR" --save_path "$METHOD_PATH"
        --seed "$SEED" --device cuda --alg "$alg" --model "$MODEL"
        --unseen_client_id "$fold" --iters 200 --wk_iters 1 --batch 32
        --eval_every 5 --patience 8 --min_train_rounds 50 --min_delta 0.001
        --lr "$LR" "${EXTRA[@]}" --resume)
    if [[ -n "${CLIP_COVIDXR_SPLIT_DIR:-}" ]]; then
        COMMAND+=(--covidxr_split_dir "$CLIP_COVIDXR_SPLIT_DIR")
    fi
    if [[ "${CLIP_COVIDXR_ALLOW_QU_UNIDENTIFIED:-0}" == 1 ]]; then
        COMMAND+=(--covidxr_allow_qu_unidentified)
    fi
}

if [[ "${CLIP_PLAN_ONLY:-0}" == 1 ]]; then
    for alg in "${METHODS[@]}"; do
        for fold in "${FOLDS[@]}"; do
            build_command "$alg" "$fold"
            "$PYTHON" -c 'import json,sys; print(json.dumps(dict(method=sys.argv[1], fold=int(sys.argv[2]), log=sys.argv[3], command=sys.argv[4:])))' \
                "$alg" "$fold" "$TASK_LOG" "${COMMAND[@]}"
        done
    done
    exit 0
fi

run_one() {
    local gpu=$1 alg=$2 fold=$3
    build_command "$alg" "$fold"
    local log=$TASK_LOG
    mkdir -p "${log%/*}"
    echo "[GPU $gpu] START $alg unseen=$fold; log=$log"
    if CUDA_VISIBLE_DEVICES="$gpu" "${COMMAND[@]}" >> "$log" 2>&1; then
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
    echo "Some experiments failed. Rerun the same command to resume; logs: $SAVE_PATH/METHOD/logs" >&2
    exit 1
fi
# Refresh only the currently selected benchmark methods.
"$PYTHON" tools/aggregate_results.py --save_dir "$SAVE_PATH" --seed "$SEED" \
    --md_out "${SAVE_PATH%/}/results.md" --html_out "${SAVE_PATH%/}/results.html" \
    --title "$DATASET benchmark" --folds "$N_FOLDS"
echo "Selected experiments completed. Results: ${SAVE_PATH%/}/results.md"
