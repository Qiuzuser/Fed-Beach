#!/usr/bin/env bash
# Shared shell interface; all recipes and scheduling live in run_clip_unified.py.
set -euo pipefail
cd "$(dirname "$0")/../.."

BACKBONE=${1:-}
case "$BACKBONE" in
    biomedclip) ENTRY_SCRIPT=run_biomedclip_benchmark.sh; BACKBONE_LABEL='BiomedCLIP ViT-B/16 + PubMedBERT' ;;
    openai_clip) ENTRY_SCRIPT=run_openai_clip_benchmark.sh; BACKBONE_LABEL='OpenAI CLIP ViT-B/16' ;;
    *) echo 'Internal launcher requires a fixed biomedclip or openai_clip backbone.' >&2; exit 2 ;;
esac
shift

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    echo "Usage: bash $ENTRY_SCRIPT [GPU_IDS] [all|lora|full_lora|prompt|adapter|selective|METHOD] [all|FOLD] [OPTIONS]"
    echo "Backbone: $BACKBONE_LABEL (fixed by this entry; CLIP_BACKBONES does not override it)."
    echo 'Defaults: GPU_IDS=CUDA_VISIBLE_DEVICES (or 0), METHOD=all, FOLD=all (0..5).'
    echo 'all: 13 methods x 6 folds = 78 experiments; three LR trials each = 234 training trials.'
    echo 'lora/prompt/adapter/selective: 18 experiments / 54 trials per backbone.'
    echo 'full_lora: Full FT plus three LoRA methods, 24 experiments / 72 trials.'
    echo 'Methods: fedavg fedavglora fedsalora fedpego promptfl fedpgp tripclip'
    echo '         fedclip fedmedclip fedclipga lastkblocks fedspu clipast'
    echo 'Protocol: non-quantized FP32, AMP/TF32 off, batch 32, 1 local epoch, at most 200 rounds.'
    echo 'Validate every round; minimum 50 rounds, patience 40, min_delta=0.001 for early stopping only.'
    echo 'LR search uses visible validation only; G/U select G_val, P selects P_val.'
    echo 'CLIP_PLAN_ONLY=1 prints JSONL plans without creating outputs or starting training.'
    echo 'Environment: CLIP_UNIFIED_PYTHON, CLIP_UNIFIED_DATA_ROOT, CLIP_UNIFIED_ASSETS, CLIP_UNIFIED_SAVE_DIR.'
    echo 'Options after the three positional arguments: --seed N --single_lr --min_free_mib N'
    echo '         --python PATH --data_root PATH --assets PATH --output_root PATH --plan_only'
    echo 'Default output: result/CLIP/BACKBONE/METHOD/unseenFOLD_seedSEED/.'
    echo 'One serial queue per GPU; compatible checkpoints resume automatically.'
    exit 0
fi

# Prevent a copied option from silently changing the model named by the entry.
for argument in "$@"; do
    case "$argument" in
        --backbones|--backbones=*)
            echo "Backbone is fixed by $ENTRY_SCRIPT; use the other model entry to change it." >&2
            exit 2 ;;
    esac
done
METHOD=${2:-all}
if [[ "$METHOD" == fedlora ]]; then METHOD=fedavglora; fi
PYTHON=${CLIP_UNIFIED_PYTHON:-$PWD/.venv-clip-unified/bin/python}
command -v "$PYTHON" >/dev/null || { echo "Python executable not found: $PYTHON" >&2; exit 2; }
exec "$PYTHON" tools/clip/run_clip_unified.py "${1:-${CUDA_VISIBLE_DEVICES:-0}}" "$METHOD" "${3:-all}" \
    "${@:4}" --backbones "$BACKBONE"
