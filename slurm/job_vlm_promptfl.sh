#!/bin/bash
#SBATCH --partition=a100,a800,h100
#SBATCH --job-name=vlm_promptfl
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --time=24:00:00
#SBATCH --output=/share/public/qky/code/Fed-Beach/VLM/logs/promptfl_%j.out
#SBATCH --error=/share/public/qky/code/Fed-Beach/VLM/logs/promptfl_%j.err

# PromptFL: 只训练 n_prompt=16 个 soft-prompt embeddings (~65K params)
# Foundation model 全冻结；gradient checkpointing 开启
# 每 GPU VRAM: ~16 GB (模型 14.5 + GC激活 ~1.5)

source /etc/profile.d/modules.sh
module load cuda/12.4
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate llava-med

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
cd /share/public/qky/code/Fed-Beach

mkdir -p VLM/logs
echo "Job started: $(date)"
echo "Node: $(hostname)"
echo "GPUs: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"

python main_vlm.py \
    --alg        promptfl_vlm \
    --model_name /share/public/qky/VLM/models/llava-med-v1.5-mistral-7b \
    --root_dir   /share/public/qky/datasets/ \
    --save_path  ./VLM/ \
    --iters      100 \
    --wk_iters   30 \
    --batch      2 \
    --lr         1e-3 \
    --n_prompt   16 \
    --eval_every 10 \
    --patience   3 \
    --min_delta  0.001 \
    --gradient_checkpointing \
    --seed       0 \
    --resume

echo "Job finished: $(date)"
