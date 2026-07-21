#!/bin/bash
#SBATCH --partition=h100
#SBATCH --job-name=vlm_fedavg
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1          # Full-FT: 单张80GB卡 + 8-bit Adam
#SBATCH --nodelist=g08
#SBATCH --time=36:00:00
#SBATCH --output=/share/public/qky/code/Fed-Beach/VLM/logs/fedavg_%j.out
#SBATCH --error=/share/public/qky/code/Fed-Beach/VLM/logs/fedavg_%j.err

# ── 显存分析 (Mistral-7B Full-FT) ──────────────────────────
# 模型 fp16:      14.5 GB
# 梯度 fp16:      14.5 GB
# Adam 优化器:    57.9 GB (fp32 m+v)
# 激活值:          1.5 GB (gradient_checkpointing)
# 合计:          ~88.4 GB  → 需要 2×H100 (160GB 总)
# device_map=auto 自动将模型分到两张卡，每卡约 44GB

source /etc/profile.d/modules.sh
module load cuda/12.4
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate llava-med

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /share/public/qky/code/Fed-Beach

mkdir -p VLM/logs
echo "Job started: $(date)"
echo "Node: $(hostname)"
echo "GPUs: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"

# FedAvg + Full Fine-Tuning
# 微调范围: connector (MLP projector) + Mistral-7B 全参数
# device_map='auto' 在 build_llava_med 里自动触发 (fullft模式)
python main_vlm.py \
    --alg        fedavg_vlm \
    --model_name /share/public/qky/VLM/models/llava-med-v1.5-mistral-7b \
    --root_dir   /share/public/qky/datasets/ \
    --save_path  ./VLM/ \
    --iters      100 \
    --wk_iters   30 \
    --batch      2 \
    --lr         2e-5 \
    --eval_every 10 \
    --patience   3 \
    --min_delta  0.001 \
    --gradient_checkpointing \
    --seed       0 \
    --resume

echo "Job finished: $(date)"
