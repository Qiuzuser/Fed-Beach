#!/bin/bash
#SBATCH --partition=a100,a800,h100
#SBATCH --job-name=vlm_ffalora
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4          # FFA-LoRA: 4 GPU 并行客户端训练
#SBATCH --time=24:00:00
#SBATCH --output=/share/public/qky/code/Fed-Beach/VLM/logs/ffalora_%j.out
#SBATCH --error=/share/public/qky/code/Fed-Beach/VLM/logs/ffalora_%j.err

# 显存明细 (Mistral-7B, r=8, 每块 GPU):
#   模型 fp16:     14.5 GB
#   lora_B 梯度:    0.08 GB  (lora_A 冻结，仅 lora_B 可训练)
#   Adam:           0.16 GB
#   Connector:      0.30 GB
#   激活值:         1.50 GB
#   每 GPU 合计:  ~16.5 GB -- 4xH100(80GB)，4 客户端真正并行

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

# FFA-LoRA: lora_A 冻结(不训练); connector + lora_B 聚合 (1/N 均等)
python main_vlm.py \
    --alg        ffalora_vlm \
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
