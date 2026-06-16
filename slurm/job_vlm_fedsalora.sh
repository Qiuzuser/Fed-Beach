#!/bin/bash
#SBATCH --partition=a100,a800,h100
#SBATCH --job-name=vlm_salora
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4          # FedSA-LoRA: 4 GPU 并行客户端训练
#SBATCH --time=24:00:00
#SBATCH --output=/share/public/qky/code/Fed-Beach/VLM/logs/fedsalora_%j.out
#SBATCH --error=/share/public/qky/code/Fed-Beach/VLM/logs/fedsalora_%j.err

# 显存同 FedLoRA (~16.8 GB/GPU)
# 区别: lora_B 保持本地(不广播到服务器), lora_A + connector 聚合
# 4xH100: 4 客户端同时训练，后 2 个复用 GPU0/GPU1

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

# FedSA-LoRA: connector + lora_A 全聚合; lora_B 保持本地个性化
python main_vlm.py \
    --alg        fedsalora_vlm \
    --model_name /share/public/qky/VLM/models/llava-med-v1.5-mistral-7b \
    --root_dir   /share/public/qky/datasets/ \
    --save_path  ./VLM/ \
    --iters      100 \
    --wk_iters   30 \
    --batch      2 \
    --lr         2e-4 \
    --lora_r     8 \
    --lora_alpha 16.0 \
    --eval_every 10 \
    --patience   3 \
    --min_delta  0.001 \
    --gradient_checkpointing \
    --seed       0 \
    --resume

echo "Job finished: $(date)"
