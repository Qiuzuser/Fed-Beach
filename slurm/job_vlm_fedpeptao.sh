#!/bin/bash
#SBATCH --partition=a100,a800,h100
#SBATCH --job-name=vlm_fedpeptao
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --time=24:00:00
#SBATCH --output=/share/public/qky/code/Fed-Beach/VLM/logs/fedpeptao_%j.out
#SBATCH --error=/share/public/qky/code/Fed-Beach/VLM/logs/fedpeptao_%j.err

# FedPepTAO: 只训练 PrefixEncoder (~1.31M params, 20 prefix tokens × 32 GQA layers)
# Foundation model 全冻结；GC 对 fedpeptao 模式自动禁用 (past_key_values 不兼容)
# 每 GPU VRAM: ~18 GB (模型 14.5 + 无GC激活 ~3.5)
#
# 官方论文个性化设计:
#   prompt_layer_list = 全局层 (参与 FedAvg 广播)
#   其余层 = 本地层 (每客户端保留自己训练的值 → A_P > A_G)
#   官方 LLaMA-32L 默认: range(26) = 前26层全局 + 后6层本地
#   本实现 Mistral-7B 32层: 前16层全局 + 后16层本地 (50/50分割，个性化效果更显著)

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
    --alg             fedpeptao_vlm \
    --model_name      /share/public/qky/VLM/models/llava-med-v1.5-mistral-7b \
    --root_dir        /share/public/qky/datasets/ \
    --save_path       ./VLM/ \
    --iters           100 \
    --wk_iters   0 \
    --batch           2 \
    --lr              5e-3 \
    --n_prefix_tokens  20 \
    --prompt_layer_list 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 \
    --eval_every       10 \
    --patience         3 \
    --min_delta        0.001 \
    --seed             0 \
    --resume

echo "Job finished: $(date)"
