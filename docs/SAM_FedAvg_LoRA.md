# SAM FedAvg + LoRA 核对

本方法是 `FedAvg + LoRA`（`--alg fedavglora_sam`）。冻结 SAM 的图像编码器、提示编码器和掩码解码器，
在图像编码器 qkv 的 q、v 两部分和掩码解码器 7 处注意力的 q、v 投影上加 LoRA（r=16），另训练两类输出头。
零提示、IoU 预测头冻结、数据划分、指标、选模早停和效率统计与 FedAvg 全参数相同，见 [SAM FedAvg 说明](SAM_FedAvg.md)。

## 依据

- **FedAvg**：McMahan et al., AISTATS 2017（`archive/reference/SAM/thesis/LoRA/FedAvg.pdf`）。
  参考代码 [shaoxiongji/federated-learning](https://github.com/shaoxiongji/federated-learning/tree/5a9da1acd210aef030ff3841665c6d0cc0c8be23)：
  `models/Update.py` 每次本地训练新建优化器；`models/Fed.py` 为等权平均，本 benchmark 按论文的样本加权。
- **LoRA**：Hu et al., ICLR 2022（`archive/reference/SAM/thesis/LoRA/FedAvg+LoRA.pdf`）。官方仓库
  [microsoft/LoRA](https://github.com/microsoft/LoRA/tree/c4593f060e6a368d7bb5af5273b8e42810cdef90)：
  - `loralib/layers.py`：A 用 `kaiming_uniform_(a=√5)`，B 置零，增量乘 `lora_alpha / r`；
    `MergedLinear(enable_lora=[True, False, True])` 只给融合 qkv 的 q、v 加 LoRA。
  - `examples/NLU/roberta_base_*.sh`（RoBERTa-base GLUE）：`--lora_r 8 --lora_alpha 16`，学习率 4e-4 或 5e-4，
    `--weight_decay 0.1 --warmup_ratio 0.06`。
  - 脚本未设置的项取该仓库所带 HF Trainer 的默认值：AdamW，betas=(0.9, 0.999)、eps=1e-8；线性学习率日程；
    `max_grad_norm=1.0`；bias 和 LayerNorm 不做 weight decay。LoRA 不加 dropout，LoRA 参数与分类头一起训练。
- **插入位置**：CellSeg1（Zhou et al., arXiv 2412.01410）：
  - 图像编码器每个 block 的 q、v；
  - 掩码解码器全部注意力的 q、v；
  - SAM 原有权重和提示编码器全部冻结。

## 实际配置

| 参数 | 值 | 来源 |
|---|---|---|
| r | 16 | 用户指定；官方 RoBERTa-base 为 8，README 的 `lora.Linear` 示例为 16 |
| α | 16，缩放 α/r = 1 | 官方 RoBERTa-base 取 16；LoRA 论文 4.1 节把 α 视为与 r 无关的常数（“set α to the first r we try and do not tune it”） |
| LoRA dropout | 0 | 官方 NLU 脚本未设置，loralib 默认 0 |
| 位置 | 编码器 12 个 qkv 的 q、v；解码器 7 处注意力的 q_proj、v_proj | CellSeg1 |
| 可训练参数 | LoRA 684,032（编码器 589,824，解码器 94,208）+ 输出头 10 = 684,042，Params 记为 0.7M(0.73%) | — |
| 优化器 | AdamW，betas=(0.9, 0.999)，eps=1e-8 | HF Trainer 默认 |
| 学习率 | 5e-4 | RoBERTa-base 八个 GLUE 任务里 4e-4、5e-4 各占一半，取 README 结果表第一项 MNLI 的 5e-4 |
| weight decay | 0.1，bias 不衰减 | 官方脚本与 HF Trainer 的参数分组 |
| 学习率日程 | 6% 线性 warmup，之后线性衰减到 0 | 官方脚本与 HF `get_linear_schedule_with_warmup` |
| 梯度裁剪 | 全局范数 1.0 | HF Trainer 默认 |
| 精度 / batch / 轮数 | FP32（关 TF32）/ 4 / 最多 200 轮，每轮本地 1 epoch | 本 benchmark |
| 损失 | Dice + BCE，与 FedAvg 全参数相同 | 本 benchmark |
| 聚合 | A、B、输出头分别按可见客户端训练样本数加权平均后广播；没有私有参数，P=G | FedAvg 论文 |
| 优化器生命周期 | 每个客户端每轮新建 AdamW，不跨轮保留动量 | shaoxiongji/federated-learning |

## 联邦适配与实现差异

- **学习率日程**：官方是集中式训练，总步数等于 epoch 数乘每个 epoch 的步数。这里按每个客户端的累计本地步数计算：
  - 总步数 = 200 轮 × 该客户端每轮的步数；warmup = ceil(6% × 总步数)，所以每个客户端都是前 12 轮 warmup。
  - 日程位置由轮次直接算出，续训不需要另存调度器状态；早停时日程在中途结束。
  - HF 第 0 步的学习率倍率为 0，这里保持一致。
- **不合并权重**：loralib 默认在 `eval()` 时把 BA 合并进冻结权重，`train()` 时再减掉。联邦训练每轮都要替换 A、B，
  在合并状态下替换会让冻结权重带上过期的增量，反复合并、拆分还会累积浮点误差。这里始终不合并；
  前向数值与 loralib 未合并时相同。
- **编码器 q、v 的实现**：用两组独立的 (A_q, B_q)、(A_v, B_v)，与 `MergedLinear` 的分组卷积实现数学等价，
  A 的初始化分布也相同（fan_in 都是 768）；计算上走低秩路径，不显式构造 2304×768 的增量矩阵。
- **A 的初始化**：论文写的是随机高斯，代码用 Kaiming 均匀，这里按代码仓库实现。
- **weight decay 的位置**：官方所带的旧版 `transformers.AdamW` 在 Adam 更新之后做解耦衰减，
  `torch.optim.AdamW` 在更新之前做，两者只差 lr×wd 量级的二阶小量，这里用 PyTorch 实现。
- **不沿用 CellSeg1 的提示与任务形式**：CellSeg1 训练时从细胞掩码采样点、推理时用网格点做实例分割；
  这里按本 benchmark 零提示做 OD/OC 语义分割。CellSeg1 用 ViT-H、512 输入，这里统一用 ViT-B、1024 输入。

## 效率

- **Params**：0.7M(0.73%)，分母为原版完整 SAM 的 93,735,472 个参数。
- **通信**：每轮每个可见客户端上传、下载各 684,042 个 FP32 参数（约 2.61 MiB），三个可见客户端每轮约 15.7 MiB，
  约为全参数 FedAvg 的 0.73%。
- **显存**：冻结的编码器仍要为 LoRA 的梯度保存激活，训练显存与全参数同一量级，只少了全参数的梯度和 AdamW 状态。
  GPU 冒烟测试（batch 1）的训练峰值为 7.59 GiB；batch 4 的数值以正式实验记录为准。

## 输出与运行

结果写在 `result/SAM/fedavglora_sam/`，文件结构同 FedAvg 全参数。

```bash
SAM_PYTHON=/public/xingyuezhao/miniconda3/envs/fedfms/bin/python \
bash run_sam_benchmark.sh <GPU_IDS> fedavglora_sam all
python tools/sam/summarize_sam.py --save_dir ./result/SAM --print
```

## 验证

`tests/test_sam_lora.py`：
- 编码器 q/v LoRA 与 loralib `MergedLinear(enable_lora=[True, False, True])` 的前向数值一致，k 部分不变；
- 注入位置（编码器每个 qkv，解码器 7 处注意力的 q_proj、v_proj，k_proj、out_proj 不变）、只有 LoRA 和输出头可训练；
- 初始时输出与原模型完全相同，A 的梯度为 0、B 有梯度、冻结权重没有梯度；
- 真实 ViT-B 在 r=16 时的参数量；
- 学习率倍率与 HF 一致；优化器分组（bias 不衰减）、逐步学习率、梯度裁剪、冻结权重训练后不变、通信量；
- 默认配置与续训指纹，以及全参数 FedAvg 的指纹不受 LoRA 参数影响（正在运行的 FedAvg 实验可以续训）。

GPU 上用真实 SAM 权重：注入 LoRA 后初始输出与原模型的最大差为 0，可训练参数 684,042；2 轮冒烟测试
（每个划分 8 张图、batch 1）流程正常，每轮通信 15.66 MiB，checkpoint 只含 LoRA 与输出头（最新 checkpoint 约 5.5 MB）。
