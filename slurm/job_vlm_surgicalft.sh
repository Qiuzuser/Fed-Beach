#!/bin/bash
#SBATCH --partition=a100,a800,h100
#SBATCH --job-name=vlm_surgicalft
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4          # Surgical FT: 4 GPU 并行客户端，每 GPU 一份模型副本
#SBATCH --time=48:00:00
#SBATCH --output=/share/public/qky/code/Fed-Beach/VLM/logs/surgicalft_%j.out
#SBATCH --error=/share/public/qky/code/Fed-Beach/VLM/logs/surgicalft_%j.err

# 显存明细 (Mistral-7B, surgical_n_layers=8, 每块 GPU):
#   模型 bf16:           14.4 GB
#   梯度 (1765M×2B):     3.5 GB
#   8-bit AdamW m+v:     3.5 GB  (bitsandbytes, 8-bit optimizer states)
#   激活值 (GC):          1.5 GB
#   每 GPU 合计:        ~23 GB  → A100(40GB)/H100(80GB) 均可
#
# 通信开销 (每轮):
#   layers 0-7 + connector (bf16): ≈ 3.5 GB/round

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

# Surgical FT + FedAvg:
#   - connector 全量训练 + FedAvg 聚合
#   - Mistral-7B 前 8 层（decoder layers 0-7）全参数训练 + FedAvg 聚合
#   - 后 24 层保持冻结（减少域过拟合，提升 A_U）
#   - 8-bit AdamW 节省显存（base_vlm.py 对 surgical 模式自动启用）
python main_vlm.py \
    --alg              surgicalft_vlm \
    --model_name       /share/public/qky/VLM/models/llava-med-v1.5-mistral-7b \
    --root_dir         /share/public/qky/datasets/ \
    --save_path        ./VLM/ \
    --iters            200 \
    --wk_iters         0 \
    --batch            2 \
    --lr               2e-4 \
    --surgical_n_layers 8 \
    --eval_every       10 \
    --patience         3 \
    --min_delta        0.001 \
    --gradient_checkpointing \
    --seed             0 \
    --resume

echo "Job finished: $(date)"
