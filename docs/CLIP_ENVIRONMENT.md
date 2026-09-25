# 本服务器的 CLIP 环境

配置与验证日期：2026-09-25。项目路径：`/root/autodl-tmp/code/Fed-Beach`。

## 使用

每次打开终端后，在 Bash 中执行：

```bash
cd /root/autodl-tmp/code/Fed-Beach
source tools/activate_clip_env.sh
python main_leave_one_out.py --help
```

激活脚本同时设置 `CLIP_PYTHON`、`HF_ENDPOINT=https://hf-mirror.com` 和
项目内的 `HF_HOME=.cache/huggingface`。请使用这个脚本激活，确保实验读取正确的模型缓存。
虚拟环境的 pip 已设置清华镜像。

数据集就绪后，设置数据集父目录再启动，例如：

```bash
export CLIP_DATA_ROOT=/实际的数据集父目录
bash run_isic_benchmark.sh 0 fedavglora 0
# 使用四张卡执行完整方法/折队列：
# bash run_isic_benchmark.sh 0,1,2,3 all all
```

`CLIP_DATA_ROOT` 下应包含相应的 `fed-isic2019/`、`FedGDR/`、
`camelyon17_v1.0/` 或 `FL-COVID-XR/`。
本次检查时 `/root/autodl-tmp/database/` 为空，项目内 `data/fed_isic2019`
仍指向旧机器路径 `/public/qky/datasets/fed-isic2019`。环境与模型已就绪，
本次未准备数据集或启动正式训练；运行实验前需要安装数据并设置 `CLIP_DATA_ROOT`。

## 依赖

`.venv` 使用 Python 3.12.3，通过 `--system-site-packages` 复用
`/root/miniconda3` 已安装的 PyTorch 2.8.0+cu128、torchvision 0.23.0+cu128
和 CUDA 12.8 运行库。它依赖这套基础环境；额外 CLIP 依赖安装在项目的 `.venv` 中。

四张 RTX 5090 的计算能力为 sm_120，需要支持 Blackwell 的 PyTorch。
不要在此环境中安装根目录旧 `requirements.txt` 指定的 PyTorch 1.13.1。
本机验证过的直接依赖见 `requirements-clip.txt`，完整安装版本见
`.cache/clip-environment/installed-packages.txt`。

在相同基础环境中重建的命令：

```bash
python -m venv --system-site-packages .venv
source tools/activate_clip_env.sh
python -m pip config --site set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
python -m pip install -r requirements-clip.txt \
  -i https://pypi.tuna.tsinghua.edu.cn/simple
```

若迁移到其他服务器，需先安装匹配的 Python 和 CUDA 12.8 版 PyTorch/torchvision。

## 模型缓存与镜像

已通过 `hf-mirror.com` 下载：

- `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`：完整模型权重和 OpenCLIP 配置。
- `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract`：文本编码器配置和分词器文件；
  其训练后的权重已包含在 BiomedCLIP 完整模型内。

缓存位于项目 `.cache/huggingface/hub/`，总计约 748 MiB；完整权重的 SHA-256
已与下载缓存的内容哈希核对一致。具体 revision、校验值和文件清单见
`.cache/clip-environment/model-cache.json`。缓存和虚拟环境均已被 Git 忽略。
实验启动脚本默认离线运行，已验证上述缓存满足模型加载需求。

需要重新下载时（先激活环境）：

```bash
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 python - <<'PY'
import open_clip
name = 'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
open_clip.create_model_and_transforms(name)
open_clip.get_tokenizer(name)
PY
```

## 验证结果

- `python -m pip check`：通过。
- CLIP、图像变换、启动器、结果工具与实验协议的现有测试：165 passed，7 skipped。
- 四张 GPU：BF16 矩阵前向和反向检查通过。
- 全部 13 个 CLIP 方法对应模型：离线加载真实权重，在 GPU 0 上用随机图像
  完成 BF16 前向、交叉熵反向、有限梯度检查及一次参数更新。
  这是模型环境冒烟检查，不是完整联邦训练或真实数据精度验证。
- `main_leave_one_out.py --help` 和 ISIC 启动器的 `CLIP_PLAN_ONLY=1`：通过，
  已验证 13 方法 × 6 折共 78 条不重复的任务命令。

重新检查（无需数据集或网络）：

```bash
source tools/activate_clip_env.sh
python tools/check_clip_env.py
# 只检查某个方法：
python tools/check_clip_env.py --methods fedavglora --report /tmp/clip-lora-smoke.json
```

检查使用随机图像、三个类别和 batch size 2；所有模型使用一次 SGD 更新来验证梯度链路，
不代表各算法的正式优化器配方。CLIP-AST 使用固定参数子集，不执行正式的搜索阶段。
联邦聚合、FedMedCLIP 的私有 MLP 和真实数据精度不在该模型检查的覆盖范围内。

GPU 检查详情保存在 `.cache/clip-environment/gpu-smoke.json`，运行日志位于同目录
`gpu-smoke.log`；现有测试日志为 `tests.log`，启动计划为 `isic-plan.jsonl`。
