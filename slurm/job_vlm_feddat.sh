#!/bin/bash
#SBATCH --partition=a100,a800,h100
#SBATCH --job-name=vlm_feddat
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --time=36:00:00
#SBATCH --output=/share/public/qky/code/Fed-Beach/VLM/logs/feddat_%j.out
#SBATCH --error=/share/public/qky/code/Fed-Beach/VLM/logs/feddat_%j.err

# FedDAT: connector + 双适配器 (As 全局聚合 + Ac 本地个性化) + MKD 双向 KL
# 每步做两次 forward (DAT + Global)；GC 对 feddat 自动禁用
# 可训练参数: connector ~21M + As ~16.9M + Ac ~16.9M = ~54.8M (0.77%)
# 每 GPU VRAM: ~22 GB (模型 14.5 + 两次激活 ~7)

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
    --alg          feddat_vlm \
    --model_name   /share/public/qky/VLM/models/llava-med-v1.5-mistral-7b \
    --root_dir     /share/public/qky/datasets/ \
    --save_path    ./VLM/ \
    --iters        100 \
    --wk_iters     30 \
    --batch        1 \
    --lr           1e-4 \
    --adapter_size 64 \
    --dat_alpha    0.5 \
    --dat_beta     0.5 \
    --eval_every   10 \
    --patience     3 \
    --min_delta    0.001 \
    --seed         0 \
    --resume

echo "Job finished: $(date)"
