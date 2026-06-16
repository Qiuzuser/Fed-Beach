#!/bin/bash
#SBATCH --partition=a100,a800,h100
#SBATCH --job-name=vlm_fedlora
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4          # FedLoRA: 4 GPU 并行客户端训练，每 GPU 一份模型副本
#SBATCH --time=24:00:00
#SBATCH --output=/share/public/qky/code/Fed-Beach/VLM/logs/fedlora_%j.out
#SBATCH --error=/share/public/qky/code/Fed-Beach/VLM/logs/fedlora_%j.err

# 显存明细 (Mistral-7B, r=8, Q+V LoRA, 每块 GPU):
#   模型 fp16:     14.5 GB
#   LoRA 梯度:      0.16 GB  (3.4M trainable params x 4B)
#   Adam 优化器:    0.33 GB  (3.4M x 8B fp32)
#   Connector:      0.30 GB  (训练+梯度+优化器)
#   激活值:         1.50 GB  (gradient_checkpointing)
#   每 GPU 合计:  ~16.8 GB -- 4xH100(80GB)，4 客户端真正并行
#   6 客户端：前 4 个同时训练，后 2 个复用 GPU0/GPU1（GPU 锁串行）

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

# FedLoRA: connector 全量 + LLM lora_A + lora_B 全聚合
python main_vlm.py \
    --alg        fedavglora_vlm \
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
