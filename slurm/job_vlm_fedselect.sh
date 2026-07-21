#!/bin/bash
#SBATCH --partition=a100,a800,h100
#SBATCH --job-name=vlm_fedselect
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4          # FedSelect: 4 replicas (一卡一份), 最多 4 客户端并行
#SBATCH --time=48:00:00
#SBATCH --output=/share/public/qky/code/Fed-Beach/VLM/logs/fedselect_%j.out
#SBATCH --error=/share/public/qky/code/Fed-Beach/VLM/logs/fedselect_%j.err

# 显存明细 (Mistral-7B, fedselect_frac=0.25 → 8/32 层, 每块 GPU):
#   模型 bf16:                       14.4 GB
#   探针梯度 (all 32L, 临时):        14.0 GB  (probe 后立即清零)
#   8-bit AdamW (8L selected + proj):  3.5 GB  (每轮新建, 仅选中层)
#   激活值 (GC):                       1.5 GB
#   每 GPU 合计:                      ~33 GB  → A100(40GB)/H100(80GB) 均可
#
# 通信开销 (每轮, 8 层 + projector, bf16):
#   ≈ (1744M + 21M) × 2 bytes ≈ 3.5 GB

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

# FedSelect + selective FedAvg:
#   - 每轮每客户端用梯度 L2 范数选出 top-25% LLM 层 (8/32 层) 进行训练
#   - 选中层参数通过加权 FedAvg 聚合; 未被任何客户端选中的层保留上轮全局值
#   - Projector 始终参与全局聚合
#   - 聚合后: 选中层保留客户端本地训练值(个性化), 未选中层接收全局聚合值
#   - 不同专科客户端选中不同层 → 结构级个性化 (A_P > A_G)
python main_vlm.py \
    --alg              fedselect_vlm \
    --model_name       /share/public/qky/VLM/models/llava-med-v1.5-mistral-7b \
    --root_dir         /share/public/qky/datasets/ \
    --save_path        ./VLM/ \
    --iters            200 \
    --wk_iters         0 \
    --batch            2 \
    --lr               2e-4 \
    --fedselect_frac   0.25 \
    --fedselect_probe  2 \
    --eval_every       10 \
    --patience         3 \
    --min_delta        0.001 \
    --gradient_checkpointing \
    --seed             0 \
    --resume

echo "Job finished: $(date)"
