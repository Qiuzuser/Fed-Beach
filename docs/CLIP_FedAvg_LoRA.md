# FedAvg + CLIP-LoRA 实现核对与当前配置

> 当前ISIC双骨干统一配方见[统一全参/LoRA框架](CLIP_UNIFIED_LORA.md)。本文件保留原方法与历史入口的配方依据。

2026-09-23核对。结论：原实现的双塔全层Q/K/V注入和A/B分别聚合方向正确，但SGD、rank、alpha、dropout、缩放、学习率调度及客户端等权聚合不符合此次指定的官方配置，现已校正。

## 依据

- [CLIP-LoRA论文](/data/zlh/thesis/CLIP/CLIP-LoRA.pdf)，第5页第4节：两座编码器的所有层，Q/K/V，rank=2，dropout=0.25，lr=2e-4，cosine scheduler，batch=32。原论文的训练步数为500 × shots。
- [FedAvg论文](/data/zlh/thesis/CLIP/FedAvg.pdf)，第3页的加权平均说明和第4页Algorithm 1：客户端参数按训练样本量加权。该论文没有提出LoRA；本项目将FedAvg作用在LoRA的A和B上。
- [官方仓库](https://github.com/MaxZanella/CLIP-LoRA)，本地版本`ce3701ba370576f082e1295fbd90760961ead724`，工作树无修改。具体参考 [run_utils.py](/data/zlh/code/CLIP/CLIP-LoRA/run_utils.py)、[lora.py](/data/zlh/code/CLIP/CLIP-LoRA/lora.py)、[loralib/layers.py](/data/zlh/code/CLIP/CLIP-LoRA/loralib/layers.py)、[main.py](/data/zlh/code/CLIP/CLIP-LoRA/main.py)。这些是官方固定配置，不代表已经在本项目医学数据上验证为最优。

## 模型与参数

| 项目 | 当前FedAvg+LoRA设置 |
|---|---|
| 基础模型 | 完整BiomedCLIP，非量化；图像ViT 12层、文本PubMedBERT 12层 |
| 注入部位 | 两座Transformer全部层的Attention Q、K、V；不注入Attention输出、MLP、投影头 |
| 可训练范围 | 仅72个投影上的144个LoRA A/B张量；基础模型、bias、norm、投影头冻结 |
| rank / alpha | 2 / 1 |
| LoRA缩放 | `alpha / sqrt(rank)`，此细节以官方仓库实际代码为准 |
| 输入dropout | 0.25；两塔均启用，Q/K/V分别采样；评估时关闭 |
| 初始化 | A为Kaiming uniform，B为0；客户端从同一服务器模型复制 |
| 分类 | 图文特征L2归一化后余弦相似度；固定logit乘数100；分类交叉熵 |
| 优化器 | AdamW，lr=2e-4，weight_decay=0.01，betas=(0.9,0.999)，eps=1e-8 |
| 调度器 | CosineAnnealingLR，eta_min=1e-6，每次本地optimizer.step后更新，无warmup |
| 训练图像增强 | 官方RandomResizedCrop(224, scale=(0.08,1), BICUBIC)、随机水平翻转0.5、CLIP均值方差归一化 |
| 文本模板 | `This is a dermoscopic image of {class_name}.`，沿用benchmark类别标签 |
| 参数量 | 221,184，图像塔110,592、文本塔110,592；`0.221M (0.113%)`，分母为完整BiomedCLIP的195,902,721个参数 |

图像ViT原生将Q/K/V存为一个fused linear；实现为三个独立低秩分支。文本BERT原生具有query/key/value三个linear，分别包装。两种存储方式覆盖相同的三个Attention投影。

## 联邦聚合与预算适配

只统计可见客户端的原始训练划分样本数，令`p_i = n_i / sum_visible(n_j)`：

```text
A_global = sum_visible(p_i * A_i)
B_global = sum_visible(p_i * B_i)
```

聚合完成后向可见客户端广播两组因子。不会先平均`B_i @ A_i`再做分解；`B_global @ A_global`通常不等于`sum(p_i * B_i @ A_i)`，这是当前FedAvg+LoRA基线的明确口径。被留出的客户端不参与本地更新、统计权重、上传或广播；其模型副本也不会贡献零权重乘NaN等数值污染。

原始FedAvg使用本地SGD；本基线结合其参数聚合规则与CLIP-LoRA的AdamW本地训练。客户端独立保留AdamW动量状态，服务器不平均优化器状态。

保留既定benchmark协议：最多200通信轮，每轮本地1 epoch，batch=32，BF16 autocast；每5轮验证，至少50轮，patience=8，min_delta=0.001，按验证X严格最大选模；测试使用BACC和G/P/U/O。四个CLIP启动脚本中的FedAvg+LoRA均开启完整记录，每10轮保存最新checkpoint，结束或早停轮补存，验证新高保存最佳checkpoint。

由于原论文是集中式few-shot实验，本项目不采用固定`500 × shots`步数。每个客户端的余弦退火周期为`T_max = 最大通信轮数 × 本地epoch数 × len(本地训练DataLoader)`，按本地mini-batch更新且跨轮连续，不在每个通信轮重置。训练集大小不同的客户端总更新次数不同，但在同一通信轮末具有相同的余弦进度。早停不会事后缩短T_max。调度器、AdamW状态、随机状态和样本加权信息均保存恢复。

验证/测试的数据划分、预处理及客户端宏平均不变；训练参数的样本加权与BACC的客户端宏平均是不同定义。BF16、BiomedCLIP、联邦预算、验证选模都是对原官方CLIP/FP16/few-shot协议的适配，应在论文中声明。FedSA-LoRA和PEGO保留各自配置，没有统一为FedAvg+LoRA的优化器。

当前正在运行的ISIC全参数FedAvg实验继续采用其原始配置（包括客户端等权聚合），未被重启。若后续要将所有方法统一为样本加权，需另行统一实验协议与重跑范围，不能将不同聚合口径的历史结果混写成同一配置。

## 使用与兼容性

四个入口分别为`tools/clip/run_isic_legacy_benchmark.sh`、`run_gdr_benchmark.sh`、`run_camelyon17_benchmark.sh`、`run_covidxr_benchmark.sh`，方法名`fedavglora`。示例（需要空闲GPU时自行选择GPU编号）：

```bash
CLIP_DATA_ROOT=/data/zlh/datasets/ \
CLIP_SAVE_DIR=/data/zlh/code/Fed-Beach/CLIP_new/ISIC_LoRA/ \
CLIP_PYTHON=/home/zhuanglinhao/miniconda3/envs/qkyfl/bin/python \
bash tools/clip/run_isic_legacy_benchmark.sh 0 fedavglora all
```

本轮只校正和验证实现，没有启动新的LoRA六折正式训练。旧SGD/旧缩放/旧聚合权重checkpoint会被配置指纹拒绝；已有旧结果时使用新的输出目录，避免与旧CSV记录混合。当前完整参数和调度器周期会写入每折`*_config.json`，源码保存为`*_source.zip`。

## 验证

- CPU测试覆盖官方默认值、两塔全层Q/K/V、fused QKV独立dropout、A/B分别聚合、留出客户端排除、AdamW和逐步余弦调度，以及恢复后下一轮与连续训练结果逐张量一致。
- 直接导入本地官方`LinearLoRA`，在训练→评估→训练模式下比较输出及A/B梯度，通过数值一致性检查（rtol=1e-5，atol=2e-6）。
- 使用缓存的真实BiomedCLIP在CPU上进行两步前反向检查；确认两塔全部144个A/B张量都有非零梯度，只有LoRA参数可训练，分类输出和梯度有限。该检查验证实现，不表示已经取得正式实验精度。
