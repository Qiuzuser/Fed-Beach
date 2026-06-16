#!/bin/bash
#SBATCH --partition=a100,a800,h100
#SBATCH --job-name=vlm_llmadapter
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --time=24:00:00
#SBATCH --output=/share/public/qky/code/Fed-Beach/VLM/logs/llmadapter_%j.out
#SBATCH --error=/share/public/qky/code/Fed-Beach/VLM/logs/llmadapter_%j.err

# LLM-Adapters (AdapterH): connector + 串行 Bottleneck Adapter (r=64) 于每个 decoder MLP 后
# 可训练参数: connector ~21M + adapter 32×(4096×64×2) ~16.9M = ~37.9M (0.53%)
# GC 开启；每 GPU VRAM: ~17 GB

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
    --alg          llmadapter_vlm \
    --model_name   /share/public/qky/VLM/models/llava-med-v1.5-mistral-7b \
    --root_dir     /share/public/qky/datasets/ \
    --save_path    ./VLM/ \
    --iters        100 \
    --wk_iters     30 \
    --batch        2 \
    --lr           2e-4 \
    --adapter_size 64 \
    --eval_every   10 \
    --patience     3 \
    --min_delta    0.001 \
    --gradient_checkpointing \
    --seed         0 \
    --resume

echo "Job finished: $(date)"
