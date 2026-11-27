#!/bin/bash
# Shared implementation for the two backbone-specific root launchers.
set -euo pipefail
cd "$(dirname "$0")/../.."

BACKBONE=${1:-}
case "$BACKBONE" in
    sam) ENTRY_SCRIPT=run_sam_benchmark.sh; BACKBONE_LABEL='SAM ViT-B' ;;
    medsam) ENTRY_SCRIPT=run_medsam_benchmark.sh; BACKBONE_LABEL='MedSAM ViT-B' ;;
    *) echo 'Internal launcher requires a fixed sam or medsam backbone.' >&2; exit 2 ;;
esac
shift
BACKBONES=("$BACKBONE")

usage() {
    echo "Usage: bash $ENTRY_SCRIPT [GPU_IDS] [all|zero_train|lora|full_lora|prompt|adapter|selective|METHOD] [all|UNSEEN_CLIENT]"
    echo "Backbone: $BACKBONE_LABEL (fixed by this entry; SAM_BACKBONES does not override it)."
    echo "Use run_sam_benchmark.sh for SAM ViT-B or run_medsam_benchmark.sh for MedSAM ViT-B."
    echo "Defaults: GPU_IDS=CUDA_VISIBLE_DEVICES (or 0), METHOD=all, UNSEEN_CLIENT=all."
    echo "Default plan: 13 current methods x 7 folds = 91 tasks for this backbone."
    echo "Methods: fedavg_sam (FedAvg full fine-tuning of the SAM image encoder + mask decoder)"
    echo "         fedavglora_sam (FedAvg + LoRA on encoder/decoder q,v; r=16, alpha=16)"
    echo "         fedsalora_sam (FedSA-LoRA-SAM: share A, keep B local; native mask0; r=16)"
    echo "         fedpego_sam (FedAvg + PEGO-SAM: 4 rank-4 LoRAs per q,v projection, orthogonal regularization)"
    echo "         fedvpt_sam (FedVPT-SAM: VPT-deep prompts per encoder layer + mask decoder input prompts)"
    echo "         fedpgp_sam (FedPGP-SAM: same prompts split into shared sigma + private low-rank UV)"
    echo "         trip_sam (TRIP-SAM: 4 experts x 8 effective tokens in unified; legacy uses 4 x 2)"
    echo "         fedavgadapter_sam (FedAvg-AdapterSAM: 2 adapters per encoder block, 3 per decoder block; width=d/4)"
    echo "         ditto_sam (Ditto-AdapterSAM: persistent private Adapter/head, sample-weighted upload branch)"
    echo "         fedsdaf_sam (FedSDAF-SAM: 30 dual-adapter sites, private knowledge interaction, bidirectional distillation)"
    echo "         feddgga_sam (explicit comparison: validation-gap adjustment of adapter aggregation weights)"
    echo "         fedlastk_sam (FedLastK-SAM: encoder blocks 6..11 + decoder blocks 0..1 + full pretrained neck)"
    echo "         fedavglateft_sam (explicit comparison: late encoder blocks + full effective mask decoder; frozen neck)"
    echo "         fedspu_sam (FedSPU-SAM: random neuron connections, about 50% encoder updates; unified recipe)"
    echo "         fedavggps_sam (FedAvg+GPS-SAM: one source-train gradient pass; fixed per-neuron top-1 connections)"
    echo "Named rerun: FedSAv2 (FedSA with the FedAvg+LoRA AdamW recipe; invoke explicitly)"
    echo "FedSAv2: G/U average only B and use one private head selected on visible validation."
    echo "Unseen clients: 0=PanNuke-Adrenal 1=PanNuke-Esophagus 2=PanNuke-Bile 3=PanNuke-Uterus 4=MoNuSAC2020 5=TNBC 6=MoNuSeg"
    echo "Environment: SAM_PYTHON, SAM_DATA_ROOT, SAM_SPLIT_DIR, SAM_CHECKPOINT, SAM_SAVE_DIR, SAM_SEED, SAM_DITTO_LAMBDA."
    echo "Nuclei only; SAM_CHECKPOINT overrides SAM weights, MEDSAM_CHECKPOINT overrides MedSAM weights."
    echo "Nuclei defaults: seven folds, native backbone normalization, eval every round, patience 40."
    echo "Nuclei recipe: unified unweighted BCE + per-image squared soft Dice (1:1, smooth=1e-5); AdamW cosine lr=1e-4 to 1e-6 over 200 client epochs, weight_decay=0.1; native mask0 output without task head."
    echo "Selection: G/U methods use G_val; P methods use P_val. SAM_RECIPE=legacy restores old recipes."
    echo "lora: three LoRA methods; full_lora: full-FT baseline plus those three methods."
    echo "prompt: FedAvg+VPT, Ditto-Prompt, TRIP; eight effective encoder/decoder tokens per branch."
    echo "All Prompt methods default to persistent per-client AdamW lr=1e-4/wd=0.1, cosine to 1e-6, no warmup; Ditto branches keep independent states."
    echo "SAM_PROMPT_OPTIMIZER=adamw_cosine is the default; adam_constant explicitly selects the historical comparison profile."
    echo "fedpgp_sam and fedavglateft_sam remain available as explicit comparison methods."
    echo "adapter: FedAvg-Adapter, Ditto-Adapter, FedSDAF-SAM; no external public data."
    echo "selective: FedLastK, FedSPU, FedAvg+SPIDER under the unified recipe."
    echo "         fedspider_sam (SPIDER soft anchor mixing; same encoder6/decoder2/neck scope as FedLastK)"
    echo "Storage: SAM_COMPACT_CHECKPOINTS=1 for lossless compression; SAM_CHECKPOINT_ROOT for separate durable checkpoints."
    echo "zero_train: frozen native single-mask output, no external prompts/head fitting; evaluates all seven folds in one pass."
    echo "Default output: result/SAM/nuclei_70_10_20/sam_unified_mask0_adamw_cosine_v4/BACKBONE/METHOD/."
    echo "Artifacts are stored under SAVE_DIR/BACKBONE/METHOD/. SAM_PLAN_ONLY=1 only prints commands."
    echo "SAM_FLAT_OUTPUT=1 omits the backbone subdirectory; use a separate SAM_SAVE_DIR per backbone."
    echo "One serial queue per GPU; different GPUs run different method/fold tasks."
    echo "Protocol: 200 rounds, 1 local epoch per branch, batch 4, FP32, minimum 50 rounds."
    echo "Both recipes validate every round with patience 40 under the current Nuclei launcher."
}
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then usage; exit 0; fi
if (( $# > 3 )); then usage >&2; exit 2; fi

GPU_IDS=${1:-${CUDA_VISIBLE_DEVICES:-0}}
METHOD=${2:-all}
UNSEEN=${3:-all}
PYTHON=${SAM_PYTHON:-python}
DATASET=${SAM_DATASET:-nuclei}
SAM_CKPT=${SAM_CHECKPOINT:-/public/xingyuezhao/research/icml/sam_vit_b_01ec64.pth}
MEDSAM_CKPT=${MEDSAM_CHECKPOINT:-./checkpoints/medsam_vit_b.pth}
SEED=${SAM_SEED:-0}
case "$DATASET" in
    nuclei)
        DATA_ROOT=${SAM_DATA_ROOT:-/public/xingyuezhao/research/icml/list/Nuclei_1024}
        SAVE_PATH=${SAM_SAVE_DIR:-./result/SAM/nuclei_70_10_20}
        N_FOLDS=7; EVAL_EVERY=1; PATIENCE=40 ;;
    *) echo 'SAM_DATASET must be nuclei.' >&2; exit 2 ;;
esac
RECIPE=${SAM_RECIPE:-}
if [[ -z "$RECIPE" ]]; then
    case "$METHOD" in FedSAv2|fedcac_sam|fedomg_sam) RECIPE=legacy ;; *) RECIPE=unified ;; esac
fi
case "$RECIPE" in
    unified)
        SAVE_PATH=${SAM_SAVE_DIR:-${SAVE_PATH%/}/sam_unified_mask0_adamw_cosine_v4}
        EVAL_EVERY=1; PATIENCE=40
        SELECTION_POLICY=${SAM_SELECTION_POLICY:-objective} ;;
    legacy) SELECTION_POLICY=${SAM_SELECTION_POLICY:-balanced} ;;
    *) echo 'SAM_RECIPE must be unified or legacy.' >&2; exit 2 ;;
esac

# One prediction per image suffices for all seven zero-training folds.
if [[ "$METHOD" == zero_train || "$METHOD" == zero_train_sam ]]; then
    if [[ "$UNSEEN" != all ]]; then
        echo 'zero_train computes all seven folds together; use all.' >&2; exit 2
    fi
    BASELINE_PATH="${SAVE_PATH%/}/$BACKBONE/zero_train_sam"
    if [[ "${SAM_FLAT_OUTPUT:-0}" == 1 ]]; then BASELINE_PATH="${SAVE_PATH%/}/zero_train_sam"; fi
    BASELINE_CKPT=$SAM_CKPT
    if [[ "$BACKBONE" == medsam ]]; then BASELINE_CKPT=$MEDSAM_CKPT; fi
    BASELINE_COMMAND=("$PYTHON" -u tools/sam/evaluate_zero_train.py --backbone "$BACKBONE"
        --sam_checkpoint "$BASELINE_CKPT" --data_root "$DATA_ROOT" --save_path "$BASELINE_PATH"
        --seed "$SEED" --eval_batch 1)
    if [[ -n "${SAM_SPLIT_DIR:-}" ]]; then BASELINE_COMMAND+=(--split_dir "$SAM_SPLIT_DIR"); fi
    if [[ "${SAM_PLAN_ONLY:-0}" == 1 ]]; then
        "$PYTHON" -c 'import json,sys; print(json.dumps(dict(method="zero_train_sam",fold="all",backbone=sys.argv[1],log=sys.argv[2],command=sys.argv[3:])))' \
            "$BACKBONE" "$BASELINE_PATH/logs/zero_train_sam.log" "${BASELINE_COMMAND[@]}"
    else
        CUDA_VISIBLE_DEVICES="${GPU_IDS%%,*}" "${BASELINE_COMMAND[@]}"
    fi
    exit 0
fi

# Optimizers and hyperparameters are method-specific; defaults live in each algorithm class.
configure_method() {
    EXTRA=()
    case "$1" in
        fedavg_sam) EXTRA=(--lr 1e-4 --weight_decay 0.01) ;;
        fedavglora_sam)
            EXTRA=(--lr 5e-4 --weight_decay 0.1 --lora_r 16 --lora_alpha 16 --lora_dropout 0
                   --warmup_ratio 0.06 --max_grad_norm 1.0) ;;
        fedsalora_sam)
            EXTRA=(--lr 0.02 --weight_decay 0 --lora_r 16 --lora_alpha 16 --lora_dropout 0.05) ;;
        FedSAv2)
            EXTRA=(--lr 5e-4 --weight_decay 0.1 --lora_r 16 --lora_alpha 16 --lora_dropout 0
                   --warmup_ratio 0.06 --max_grad_norm 1.0 --fedsa_global_head val_select) ;;
        fedpego_sam)
            EXTRA=(--lr 5e-4 --weight_decay 0 --lora_r 4 --pego_groups 4 --pego_lambda 1e-3) ;;
        fedvpt_sam)
            EXTRA=(--lr 0.01 --weight_decay 1e-4 --prompt_tokens 8 --decoder_prompt_tokens 8
                   --prompt_dropout 0.1 --warmup_rounds 10) ;;
        fedpgp_sam)
            EXTRA=(--lr 1e-3 --weight_decay 5e-4 --prompt_tokens 8 --decoder_prompt_tokens 8
                   --pgp_rank 4 --pgp_mu 1 --pgp_temp 0.5) ;;
        ditto_prompt_sam)
            if [[ "$RECIPE" != unified ]]; then
                echo 'Ditto-PromptSAM requires SAM_RECIPE=unified.' >&2; return 2
            fi ;;
        trip_sam)
            EXTRA=(--lr 5e-4 --weight_decay 0.01 --prompt_tokens 8 --decoder_prompt_tokens 8 --trip_experts 4
                   --trip_alpha 1 --trip_gamma 0.8 --trip_capacity_train 1 --trip_capacity_infer 2) ;;
        fedavgadapter_sam)
            EXTRA=(--lr 1e-4 --weight_decay 0 --adapter_mlp_ratio 0.25 --adapter_scale 0.5
                   --adapter_pos_weight 2) ;;
        ditto_sam)
            if [[ "$RECIPE" != unified ]]; then
                echo 'Ditto-AdapterSAM requires SAM_RECIPE=unified.' >&2; return 2
            fi
            EXTRA=(--lr 1e-4 --weight_decay 0 --adapter_mlp_ratio 0.25 --adapter_scale 0.5
                   --adapter_pos_weight 2 --ditto_lambda "${SAM_DITTO_LAMBDA:-1}") ;;
        feddgga_sam)
            EXTRA=(--lr 1e-3 --weight_decay 5e-4 --adapter_mlp_ratio 0.25 --adapter_scale 0.5
                   --ga_momentum 0.9 --ga_step_size 0.2 --ga_lr_decay_at 0.8 --ga_lr_gamma 0.1) ;;
        fedsdaf_sam)
            if [[ "$RECIPE" != unified ]]; then
                echo 'FedSDAF-SAM requires SAM_RECIPE=unified.' >&2; return 2
            fi ;;
        fedavglateft_sam)
            EXTRA=(--lr 1e-4 --weight_decay 0 --lateft_last_k 6 --lateft_pos_weight 2) ;;
        fedlastk_sam|fedspider_sam)
            if [[ "$RECIPE" != unified ]]; then
                echo 'FedLastK-SAM requires SAM_RECIPE=unified.' >&2; return 2
            fi ;;
        fedspu_sam)
            if [[ "$RECIPE" != unified ]]; then
                echo 'FedSPU-SAM requires SAM_RECIPE=unified.' >&2; return 2
            fi
            EXTRA=(--lr 1e-4 --weight_decay 0 --spu_target_fraction 0.5) ;;
        fedavggps_sam)
            if [[ "$RECIPE" != unified ]]; then
                echo 'GPS-SAM requires SAM_RECIPE=unified.' >&2; return 2
            fi
            EXTRA=(--lr 1e-4 --weight_decay 0 --gps_k 1) ;;
        fedcac_sam)
            EXTRA=(--lr 0.1 --weight_decay 0 --lateft_last_k 6 --fedcac_momentum 0.9
                   --fedcac_tau 0.5 --fedcac_beta 100) ;;
        fedomg_sam)
            EXTRA=(--lr 1e-3 --weight_decay 5e-4 --lateft_last_k 6 --omg_momentum 0.9
                   --omg_global_lr 0.5 --omg_c 0.5 --omg_lr_decay_at 0.8 --omg_lr_gamma 0.1) ;;
        *) echo "Unknown SAM method: $1 (see --help)" >&2; return 2 ;;
    esac
    if [[ "$RECIPE" == unified ]]; then
        case "$1" in
            fedavg_sam) EXTRA=(--lr 1e-4 --weight_decay 0.1) ;;
            ditto_sam) EXTRA=(--lr 1e-4 --weight_decay 0.1 --adapter_mlp_ratio 0.25 --adapter_scale 0.5
                              --adapter_pos_weight 1 --ditto_lambda "${SAM_DITTO_LAMBDA:-1}" --max_grad_norm 0) ;;
            fedavglora_sam|fedsalora_sam)
                EXTRA=(--lr 1e-4 --weight_decay 0.1 --lora_r 16 --lora_alpha 16 --lora_dropout 0
                       --warmup_ratio 0 --max_grad_norm 0)
                if [[ "$1" == fedsalora_sam ]]; then EXTRA+=(--fedsa_global_head none); fi ;;
            fedpego_sam)
                EXTRA=(--lr 1e-4 --weight_decay 0.1 --lora_r 4 --pego_groups 4 --pego_lambda 1e-3
                       --lora_dropout 0 --warmup_ratio 0 --max_grad_norm 0) ;;
            fedvpt_sam|fedpgp_sam|ditto_prompt_sam|trip_sam)
                local profile=${SAM_PROMPT_OPTIMIZER:-adamw_cosine} decay=0.1
                case "$profile" in
                    adam_constant) decay=0 ;;
                    adamw_cosine) ;;
                    *) echo 'SAM_PROMPT_OPTIMIZER must be adam_constant or adamw_cosine.' >&2; return 2 ;;
                esac
                EXTRA=(--lr 1e-4 --weight_decay "$decay" --prompt_tokens 8 --decoder_prompt_tokens 8
                       --prompt_dropout 0 --warmup_rounds 0 --max_grad_norm 0)
                EXTRA+=(--prompt_optimizer "$profile")
                if [[ "$1" == ditto_prompt_sam ]]; then EXTRA+=(--ditto_lambda "${SAM_DITTO_LAMBDA:-1}"); fi
                if [[ "$1" == fedpgp_sam ]]; then EXTRA+=(--pgp_rank 4 --pgp_mu 1 --pgp_temp 0.5); fi
                if [[ "$1" == trip_sam ]]; then
                    EXTRA+=(--trip_experts 4 --trip_alpha 1 --trip_gamma 1
                            --trip_capacity_train 1 --trip_capacity_infer 2)
                fi ;;
            fedavgadapter_sam|feddgga_sam|fedsdaf_sam)
                EXTRA=(--lr 1e-4 --weight_decay 0.1 --adapter_mlp_ratio 0.25 --adapter_scale 0.5
                       --adapter_pos_weight 1 --max_grad_norm 0)

                if [[ "$1" == feddgga_sam ]]; then
                    EXTRA+=(--ga_momentum 0 --ga_step_size 0.2 --ga_lr_decay_at 1 --ga_lr_gamma 1)
                fi ;;
            fedavglateft_sam)
                EXTRA=(--lr 1e-4 --weight_decay 0.1 --lateft_last_k 6 --lateft_pos_weight 1 --max_grad_norm 0) ;;
            fedlastk_sam|fedspider_sam)
                EXTRA=(--lr 1e-4 --weight_decay 0.1 --lastk_encoder_k 6 --lastk_decoder_k 2 --max_grad_norm 0) ;;
            fedspu_sam)
                EXTRA=(--lr 1e-4 --weight_decay 0.1 --spu_target_fraction 0.5 --max_grad_norm 0) ;;
            fedavggps_sam)
                EXTRA=(--lr 1e-4 --weight_decay 0.1 --gps_k 1 --max_grad_norm 0) ;;
            FedSAv2) echo 'FedSAv2 is historical; use SAM_RECIPE=legacy or unified fedsalora_sam.' >&2; return 2 ;;
        esac
    fi
}

METHODS=(fedavg_sam fedavglora_sam fedsalora_sam fedpego_sam fedvpt_sam fedpgp_sam trip_sam fedavgadapter_sam feddgga_sam fedavglateft_sam)
if [[ "$RECIPE" == unified ]]; then
    METHODS=(fedavg_sam fedavglora_sam fedsalora_sam fedpego_sam fedvpt_sam ditto_prompt_sam trip_sam fedavgadapter_sam ditto_sam fedsdaf_sam fedlastk_sam fedspu_sam fedspider_sam)
fi
case "$METHOD" in
    all) ;;
    lora) METHODS=(fedavglora_sam fedsalora_sam fedpego_sam) ;;
    full_lora) METHODS=(fedavg_sam fedavglora_sam fedsalora_sam fedpego_sam) ;;
    prompt)
        if [[ "$RECIPE" != unified ]]; then echo 'prompt requires SAM_RECIPE=unified.' >&2; exit 2; fi
        METHODS=(fedvpt_sam ditto_prompt_sam trip_sam) ;;
    adapter)
        if [[ "$RECIPE" != unified ]]; then echo 'adapter requires SAM_RECIPE=unified.' >&2; exit 2; fi
        METHODS=(fedavgadapter_sam ditto_sam fedsdaf_sam) ;;
    selective)
        if [[ "$RECIPE" != unified ]]; then echo 'selective requires SAM_RECIPE=unified.' >&2; exit 2; fi
        METHODS=(fedlastk_sam fedspu_sam fedspider_sam) ;;
    *) configure_method "$METHOD"; METHODS=("$METHOD") ;;
esac
# Validate the entire selection before printing a plan or starting any task.
for alg in "${METHODS[@]}"; do configure_method "$alg"; done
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
    local alg=$1 fold=$2 backbone=$3 checkpoint=$SAM_CKPT
    configure_method "$alg" || return
    METHOD_PATH="${SAVE_PATH%/}/${alg}"
    if [[ "${SAM_FLAT_OUTPUT:-0}" != 1 && ( "$DATASET" == nuclei || "$backbone" != sam ) ]]; then
        METHOD_PATH="${SAVE_PATH%/}/${backbone}/${alg}"
    fi
    if [[ "$backbone" == medsam ]]; then checkpoint=$MEDSAM_CKPT; fi
    TASK_LOG="${METHOD_PATH}/logs/${alg}_unseen${fold}_seed${SEED}.log"
    COMMAND=("$PYTHON" -u main_sam.py
        --alg "$alg" --dataset "$DATASET" --backbone "$backbone"
        --recipe "$RECIPE" --selection_policy "$SELECTION_POLICY"
        --data_root "$DATA_ROOT" --sam_checkpoint "$checkpoint"
        --save_path "$METHOD_PATH" --seed "$SEED" --device cuda
        --unseen_client_id "$fold" --iters 200 --batch 4
        --eval_every "$EVAL_EVERY" --patience "$PATIENCE" --min_train_rounds 50 --min_delta 0.001
        --checkpoint_every 10 "${EXTRA[@]}" --resume)
    if [[ -n "${SAM_SPLIT_DIR:-}" ]]; then
        COMMAND+=(--split_dir "$SAM_SPLIT_DIR")
    fi
    if [[ -n "${SAM_INPUT_NORMALIZATION:-}" ]]; then
        COMMAND+=(--input_normalization "$SAM_INPUT_NORMALIZATION")
    fi
    if [[ "${SAM_COMPACT_CHECKPOINTS:-0}" == 1 ]]; then
        COMMAND+=(--compact_checkpoints)
    fi
    if [[ -n "${SAM_CHECKPOINT_ROOT:-}" ]]; then
        COMMAND+=(--checkpoint_dir "${SAM_CHECKPOINT_ROOT%/}/$backbone/$alg")
    fi
}

if [[ "${SAM_PLAN_ONLY:-0}" == 1 ]]; then
  for backbone in "${BACKBONES[@]}"; do
    for alg in "${METHODS[@]}"; do
        for fold in "${FOLDS[@]}"; do
            build_command "$alg" "$fold" "$backbone"
            "$PYTHON" -c 'import json,sys; print(json.dumps(dict(method=sys.argv[1], fold=int(sys.argv[2]), log=sys.argv[3], backbone=sys.argv[4], command=sys.argv[5:])))' \
                "$alg" "$fold" "$TASK_LOG" "$backbone" "${COMMAND[@]}"
        done
    done
  done
    exit 0
fi

run_one() {
    local gpu=$1 alg=$2 fold=$3 backbone=$4
    build_command "$alg" "$fold" "$backbone" || return
    local log=$TASK_LOG
    mkdir -p "${log%/*}"
    echo "[GPU $gpu] START $backbone $alg unseen=$fold; log=$log"
    if CUDA_VISIBLE_DEVICES="$gpu" "${COMMAND[@]}" >> "$log" 2>&1; then
        echo "[GPU $gpu] DONE $backbone $alg unseen=$fold"
    else
        echo "[GPU $gpu] FAILED $backbone $alg unseen=$fold; see $log" >&2
        return 1
    fi
}

# Assign every (method, fold) exactly once, with no overlap on a given GPU.
run_queue() {
    local slot=$1 index=0 failures=0 alg fold backbone
  for backbone in "${BACKBONES[@]}"; do
    for alg in "${METHODS[@]}"; do
        for fold in "${FOLDS[@]}"; do
            if (( index % ${#GPUS[@]} == slot )); then
                run_one "${GPUS[$slot]}" "$alg" "$fold" "$backbone" || failures=1
            fi
            index=$((index + 1))
        done
    done
  done
    return "$failures"
}
# Fail before starting training if the selected backbone or shared split is missing.
if [[ "$DATASET" == nuclei ]]; then
    for backbone in "${BACKBONES[@]}"; do
        build_command "${METHODS[0]}" "${FOLDS[0]}" "$backbone"
        "${COMMAND[@]}" --device cpu --validate_only
    done
fi
echo "$DATASET / $BACKBONE_LABEL: ${#METHODS[@]} methods x ${#FOLDS[@]} folds; GPUs=$GPU_IDS; save=$SAVE_PATH"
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
    echo "Some experiments failed. Rerun the same command to resume; see the task log paths above." >&2
    exit 1
fi
for backbone in "${BACKBONES[@]}"; do
    SUMMARY_PATH=${SAVE_PATH%/}
    if [[ "${SAM_FLAT_OUTPUT:-0}" != 1 && ( "$DATASET" == nuclei || "$backbone" != sam ) ]]; then
        SUMMARY_PATH+="/$backbone"
    fi
    "$PYTHON" tools/sam/summarize_sam.py --save_dir "$SUMMARY_PATH" --seed "$SEED" --dataset "$DATASET" \
        --title "$DATASET $backbone benchmark" --md_out "$SUMMARY_PATH/results.md" --group_by_protocol
done
echo "Selected experiments completed. Results: $SAVE_PATH"
