#!/bin/bash
#SBATCH --partition=a100,a800,h100
#SBATCH --job-name=vlm_zeroshot
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1          # Zero-shot 仅推理: ~15GB
#SBATCH --time=02:00:00
#SBATCH --output=/share/public/qky/code/Fed-Beach/VLM/logs/zeroshot_%j.out
#SBATCH --error=/share/public/qky/code/Fed-Beach/VLM/logs/zeroshot_%j.err

# 显存: ~15GB (模型fp16, 无梯度)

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
    --alg        zeroshot_vlm \
    --model_name /share/public/qky/VLM/models/llava-med-v1.5-mistral-7b \
    --root_dir   /share/public/qky/datasets/ \
    --save_path  ./VLM/ \
    --batch      4 \
    --seed       0

echo "Job finished: $(date)"
