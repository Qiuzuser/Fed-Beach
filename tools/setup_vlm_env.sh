#!/bin/bash
# 在 dual 环境里安装 VLM 实验所需依赖
# 用法：在项目根目录执行 bash tools/setup_vlm_env.sh
# 只需运行一次

set -e
CONDA_ENV="dual"   # 改成你要用的环境

echo "=== 激活环境: $CONDA_ENV ==="
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

echo "=== 安装依赖 (清华镜像) ==="
pip install transformers accelerate peft \
    datasets huggingface_hub Pillow \
    sentencepiece protobuf \
    -i https://pypi.tuna.tsinghua.edu.cn/simple

echo "=== 验证 ==="
python3 -c "
import torch, transformers, peft, datasets
print('torch        :', torch.__version__)
print('transformers :', transformers.__version__)
print('peft         :', peft.__version__)
print('datasets     :', datasets.__version__)
print('CUDA available:', torch.cuda.is_available())
"
echo "=== 安装完成 ==="
