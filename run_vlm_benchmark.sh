#!/bin/bash
# One entry point for all VLM methods; optional second argument selects one.
# bash run_vlm_benchmark.sh 0,1,2,3 fedavglora_vlm
set -euo pipefail
cd "$(dirname "$0")"
usage() {
    echo "Usage: bash ${0##*/} [GPU_IDS] [all|METHOD]"
    echo "Defaults: GPU_IDS=CUDA_VISIBLE_DEVICES (or 0), METHOD=all."
    echo "Methods: zeroshot_vlm fedavg_vlm fedavglora_vlm fedsalora_vlm ffalora_vlm"
    echo "         promptfl_vlm fedpeptao_vlm llmadapter_vlm feddat_vlm bitfit_vlm"
    echo "         fedselect_vlm surgicalft_vlm"
    echo "Environment: VLM_PYTHON, VLM_MODEL, VLM_DATA_ROOT, VLM_SAVE_DIR, VLM_SEED."
    echo "Methods run sequentially; each method uses all listed GPUs for its clients."
    echo "Protocol: 200 rounds, 1 local epoch, batch 16, eval 5, patience 8, minimum 50 rounds."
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
PATIENCE=8
MIN_TRAIN_ROUNDS=50
MIN_DELTA=0.001

METHODS=(zeroshot_vlm fedavg_vlm fedavglora_vlm fedsalora_vlm ffalora_vlm
         promptfl_vlm fedpeptao_vlm llmadapter_vlm feddat_vlm bitfit_vlm
         fedselect_vlm surgicalft_vlm)
if [[ "$METHOD" != all ]]; then
    METHODS=("$METHOD")
fi
mkdir -p "$SAVE_DIR"
for ALG in "${METHODS[@]}"; do
    EXTRA=()
    case "$ALG" in
        zeroshot_vlm) LR=0 ;;
        fedavg_vlm) LR=2e-5 ;;
        fedavglora_vlm|fedsalora_vlm|ffalora_vlm)
            LR=2e-4; EXTRA=(--lora_r 8 --lora_alpha 16.0) ;;
        promptfl_vlm) LR=1e-3; EXTRA=(--n_prompt 16) ;;
        fedpeptao_vlm)
            LR=5e-3
            EXTRA=(--n_prefix_tokens 20 --prompt_layer_list
                   0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15) ;;
        llmadapter_vlm) LR=2e-4; EXTRA=(--adapter_size 64) ;;
        feddat_vlm) LR=1e-4; EXTRA=(--adapter_size 64 --dat_alpha 0.5 --dat_beta 0.5) ;;
        bitfit_vlm) LR=1e-4 ;;
        fedselect_vlm) LR=2e-4; EXTRA=(--fedselect_frac 0.25 --fedselect_probe 2) ;;
        surgicalft_vlm) LR=2e-4; EXTRA=(--surgical_n_layers 8) ;;
        *) echo "Unknown VLM method: $ALG" >&2; exit 2 ;;
    esac
    CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" main_vlm.py \
        --alg "$ALG" --model_name "$MODEL" --root_dir "$ROOT_DIR" \
        --save_path "$SAVE_DIR" --seed "$SEED" \
        --iters "$ITERS" --batch "$BATCH" --local_epochs "$LOCAL_EPOCHS" \
        --eval_every "$EVAL_EVERY" --patience "$PATIENCE" \
        --min_train_rounds "$MIN_TRAIN_ROUNDS" --min_delta "$MIN_DELTA" \
        --lr "$LR" "${EXTRA[@]}" --resume
done
