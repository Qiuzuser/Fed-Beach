#!/bin/bash
# One entry point for all VLM methods; optional second argument selects one.
# bash run_vlm_benchmark.sh 0,1,2,3 fedavglora_vlm
set -euo pipefail
cd "$(dirname "$0")"
usage() {
    echo "Usage: bash ${0##*/} [GPU_IDS] [all|METHOD]"
    echo "Defaults: GPU_IDS=CUDA_VISIBLE_DEVICES (or 0), METHOD=all."
    echo "Methods (13): fedavg_vlm fedavglora_vlm fedsalora_vlm fedpego_vlm"
    echo "              promptfl_vlm fedpgp_vlm trip_vlm feddat_vlm c2a_vlm fedsdaf_vlm"
    echo "              selectivelayer_vlm subflot_vlm spider_vlm"
    echo "Environment: VLM_PYTHON, VLM_MODEL, VLM_DATA_ROOT, VLM_SAVE_DIR, VLM_SEED, VLM_CHECKPOINT_EVERY."
    echo "Methods run sequentially; full FedAvg uses the first GPU, PEFT uses all listed GPUs."
    echo "Protocol: 200 rounds, 1 local epoch, batch 16, eval 5, patience 8, minimum 50 rounds."
    echo "Latest checkpoints: every 10 rounds and at completion/early stopping; best: validation improvement."
}
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then usage; exit 0; fi
if (( $# > 2 )); then usage >&2; exit 2; fi
GPU=${1:-${CUDA_VISIBLE_DEVICES:-0}}
METHOD=${2:-all}
PYTHON=${VLM_PYTHON:-python}
ROOT_DIR=${VLM_DATA_ROOT:-/data/zlh/datasets/}
ROOT_DIR="${ROOT_DIR%/}/"
SAVE_DIR=${VLM_SAVE_DIR:-./VLM_v3/}
MODEL=${VLM_MODEL:-/data/zlh/models/llava-med-v1.5-mistral-7b}
SEED=${VLM_SEED:-0}
ITERS=200
BATCH=16
LOCAL_EPOCHS=1
EVAL_EVERY=5
CHECKPOINT_EVERY=${VLM_CHECKPOINT_EVERY:-10}
PATIENCE=8
MIN_TRAIN_ROUNDS=50
MIN_DELTA=0.001

METHODS=(fedavg_vlm fedavglora_vlm fedsalora_vlm fedpego_vlm
         promptfl_vlm fedpgp_vlm trip_vlm feddat_vlm c2a_vlm fedsdaf_vlm
         selectivelayer_vlm subflot_vlm spider_vlm)
if [[ "$METHOD" != all ]]; then
    METHODS=("$METHOD")
fi
mkdir -p "$SAVE_DIR"
for ALG in "${METHODS[@]}"; do
    EXTRA=()
    case "$ALG" in
        fedavg_vlm)
            LR=2e-5
            EXTRA=(--warmup_ratio 0.03 --adam_beta1 0.9 --adam_beta2 0.999
                   --adam_epsilon 1e-8 --weight_decay 0.0) ;;
        fedavglora_vlm)
            LR=2e-4
            EXTRA=(--lora_r 16 --lora_alpha 1 --lora_dropout 0.25
                   --lora_eta_min 1e-6 --weight_decay 0.01 --warmup_ratio 0
                   --adam_beta1 0.9 --adam_beta2 0.999 --adam_epsilon 1e-8) ;;
        fedsalora_vlm)
            LR=0.005
            EXTRA=(--lora_r 8 --lora_alpha 16 --lora_dropout 0.05
                   --weight_decay 0 --warmup_ratio 0) ;;
        fedpego_vlm)
            LR=5e-4
            EXTRA=(--pego_groups 4 --lora_r 4 --lora_alpha 4 --lora_dropout 0
                   --pego_lambda 1e-3 --pego_chunk_rows 256 --weight_decay 0
                   --warmup_ratio 0 --adam_beta1 0.9 --adam_beta2 0.999 --adam_epsilon 1e-8) ;;
        promptfl_vlm)
            LR=1e-3
            EXTRA=(--n_prompt 16 --weight_decay 5e-4 --prompt_warmup_lr 1e-5
                   --warmup_ratio 0) ;;
        fedpgp_vlm)
            LR=1e-3
            EXTRA=(--n_prompt 16 --fedpgp_rank 4 --fedpgp_mu 1 --fedpgp_temp 0.5
                   --weight_decay 5e-4 --warmup_ratio 0) ;;
        trip_vlm)
            LR=5e-4
            EXTRA=(--n_prompt 16 --trip_experts 4 --trip_capacity_train 1 --trip_capacity_infer 2
                   --trip_anchor 1 --trip_gamma 0.8 --weight_decay 0.01 --warmup_ratio 0) ;;
        feddat_vlm) LR=1e-4; EXTRA=(--dat_reduction_factor 16 --dat_alpha 1 --dat_beta 1
                   --dat_temperature 3 --dat_schedule_epochs 15 --weight_decay 0.01 --warmup_ratio 0.1) ;;
        c2a_vlm) LR=3e-4; EXTRA=(--adapter_size 16 --c2a_task_dim 8 --c2a_con_dim 32
                   --weight_decay 0.01 --warmup_ratio 0) ;;
        fedsdaf_vlm) LR=1e-3; EXTRA=(--weight_decay 5e-4 --warmup_ratio 0) ;;
        selectivelayer_vlm)
            LR=1e-2
            EXTRA=(--sel_layers 1 --sel_balance 0 --sel_gap 1 --sel_batch -1
                   --sel_lr_decay 1 --sel_lr_decay_step 1 --weight_decay 0 --warmup_ratio 0) ;;
        subflot_vlm)
            LR=1e-2
            EXTRA=(--subflot_budget_ratio 0.05 --subflot_mu 0.5 --subflot_dynamic_mu 1
                   --subflot_mix_ratio 0.5 --subflot_mlp_groups 32 --subflot_lr_decay 1
                   --weight_decay 0 --warmup_ratio 0) ;;
        spider_vlm)
            LR=2e-4
            EXTRA=(--spider_layers 2 --spider_projector_lr 2e-5 --spider_scheduler linear
                   --spider_max_grad_norm 1 --weight_decay 0 --warmup_ratio 0
                   --adam_beta1 0.9 --adam_beta2 0.999 --adam_epsilon 1e-8) ;;
        *) echo "Unknown VLM method: $ALG" >&2; exit 2 ;;
    esac
    CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" main_vlm.py \
        --alg "$ALG" --model_name "$MODEL" --root_dir "$ROOT_DIR" \
        --save_path "$SAVE_DIR" --seed "$SEED" \
        --iters "$ITERS" --batch "$BATCH" --local_epochs "$LOCAL_EPOCHS" \
        --eval_every "$EVAL_EVERY" --checkpoint_every "$CHECKPOINT_EVERY" --patience "$PATIENCE" \
        --min_train_rounds "$MIN_TRAIN_ROUNDS" --min_delta "$MIN_DELTA" \
        --lr "$LR" "${EXTRA[@]}" --resume
done
