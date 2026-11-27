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
    echo 'all: 13 methods x 6 folds = 78 experiments / 90 training trials per backbone.'
    echo 'lora/prompt/adapter: 18 experiments / 18 trials; selective: 18 experiments / 54 trials.'
    echo 'full_lora: Full FT plus three LoRA methods, 24 experiments / 24 trials.'
    echo 'Full FT uses AdamW base lr=0.00001; LoRA/default Adapter use lr=0.001; default Prompt uses lr=0.0006. All use weight_decay=0.1 (one trial per fold).'
    echo 'These methods use no warmup; client optimizer states persist across rounds and are never aggregated.'
    echo 'Cosine minimum LR: LoRA=1e-6; Full FT and default Prompt/Adapter=0.'
    echo 'Full FT/LoRA/default Prompt/Adapter now default to a shared Linear head + image/class-text CE (1:1), ACC selection and testing.'
    echo 'Use --eval_metric auc for macro OvR AUC selection/testing with the same dual-head training recipe.'
    echo 'Prediction: equal probability fusion. Native PEGO/TRIP regularization and FedCLIP pair contrast (coefficient 1) are retained.'
    echo 'Zero-shot uses native image/class-text classification with ACC and no untrained Linear head.'
    echo 'Historical single-head BACC recipes require --no_classifier_head --eval_metric bacc and a separate output directory.'
    echo 'Methods: fedavg fedavglora fedsalora fedpego promptfl promptfolio tripclip'
    echo '         clipadapter pfedmma fedclip lastkblocks fedspu spiderclip'
    echo 'Additional explicit methods: fedclipga, fedpgp, fedmedclip, clipast and fedavg_lastk (excluded from default groups).'
    echo 'fedavg_lastk: fixed final 4 visual blocks + shared Linear head, dual CE 1:1, AUC; --last_k can override the block count.'
    echo 'Last-k/FedSPU/SPIDER: dual CE 1:1; AdamW lr=6e-5, eps=1e-8, weight_decay=0.1; persistent client moments/step, cosine to 0.'
    echo 'Adapter: CLIP-Adapter (G), pFedMMA layers 5-12 (P), FedCLIP (U); cosine eta_min=0.'
    echo 'Protocol: non-quantized FP32, AMP/TF32 off, batch 32, 1 local epoch, at most 200 rounds.'
    echo 'Validate every round; minimum 50 rounds, patience 40, min_delta=0.001 for early stopping only.'
    echo 'LR search uses visible validation only; G/U select G_val, P selects P_val.'
    echo 'CLIP_PLAN_ONLY=1 prints JSONL plans without creating outputs or starting training.'
    echo 'Environment: CLIP_UNIFIED_PYTHON, CLIP_UNIFIED_DATA_ROOT, CLIP_UNIFIED_ASSETS, CLIP_UNIFIED_SAVE_DIR.'
    echo 'Options after the three positional arguments: --seed N --single_lr --min_free_mib N'
    echo '         --python PATH --data_root PATH --assets PATH --output_root PATH --plan_only'
    echo '         --dataset isic|gdr --split_dir PATH (or CLIP_DATASET=gdr)'
    echo '         --include_zeroshot (add frozen evaluation) --idle_only (wait for GPUs without compute processes)'
    echo 'GDR: six DGDR domains, five DR grades; prepare tools/clip/prepare_gdr_split.py first.'
    echo 'GDR ACC output: result/BiomedCLIP_ACC/METHOD/ or result/OpenAI_CLIP_ACC/METHOD/; fold subdirectories below each method.'
    echo 'GDR AUC output: result/BiomedCLIP_AUC/METHOD/ or result/OpenAI_CLIP_AUC/METHOD/.'
    echo 'ISIC ACC output: result/CLIP_ISIC_ACC/MODEL_ACC/METHOD/. Historical BACC paths remain separate.'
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
