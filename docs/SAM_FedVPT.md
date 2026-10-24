# SAM FedVPT-SAM† 核对

当前Nuclei双骨干实验以 [统一Prompt框架](SAM_UNIFIED_PROMPT.md) 为准：Adam 1e-4跨轮保留状态、有效长度8、单通道5参数细胞核头。下文原优化器及旧参数预算用于 `--recipe legacy` 溯源。

本方法是 FedAvg + 视觉 prompt 微调（VPT, Jia et al., *Visual Prompt Tuning*, ECCV 2022）迁移到零提示 SAM 的版本（`--alg fedvpt_sam`），即联邦学习文献中常作为全局基线的 FedVPT。
† 表示这是适配：VPT 原为集中式 ViT 分类；这里改为联邦训练的 SAM 分割，prompt 的位置按 PTSAM 加在图像编码器每层和掩码解码器输入端。

零提示、IoU 预测头冻结、数据划分、指标、选模早停与 [FedAvg 全参数](SAM_FedAvg.md) 相同。

## 依据

- **VPT 论文**：`archive/reference/SAM/thesis/Prompt/FedVPT-SAM†.pdf`（arXiv:2203.12119v2）。附录 A.1 和表 6：
  - 优化：SGD，momentum 0.9，余弦衰减，warmup 10 个 epoch，ViT-B 共 100 个 epoch；
  - 搜索空间：base lr 在 {50, 25, 10, 5, 2.5, 1, 0.5, 0.25, 0.1, 0.05} 中搜索，再按 batch/256 线性缩放；wd 在 {0.01, 0.001, 0.0001, 0} 中搜索；
  - prompt：每层 prompt 数按验证集在 {1, 5, 10, 50, 100, 200} 中选；VPT-deep 使用 0.1 的 dropout；Xavier 均匀初始化。
- **VPT 官方仓库**：[KMnP/vpt](https://github.com/KMnP/vpt)，commit `4410440ec1b489f24f66b9fad3d9b10ff3443567`，本地位于 `archive/reference/SAM/code/Prompt/vpt`。
  - `src/configs/config.py`：默认 `SOLVER.BASE_LR=0.01`、`MODEL.PROMPT.NUM_TOKENS=5`、`MODEL.PROMPT.DROPOUT=0.0`；
  - `configs/base-prompt.yaml`：SGD，momentum 0.9，`WEIGHT_DECAY=1e-4`，cosine，`WARMUP_EPOCH=10`，`TOTAL_EPOCH=100`，batch 128；
  - `train.py`：直接使用 `SOLVER.BASE_LR`，不按 batch 缩放（缩放只出现在 `tune_*.py` 的网格搜索里）；
  - `src/solver/optimizer.py`：所有可训练参数同一 lr，只有分类头最后一层的 bias 不做 weight decay；
  - `src/solver/lr_scheduler.py` 的 `WarmupCosineSchedule`：第 e 个 epoch（从 0 开始）的倍率为 e/warmup（e<warmup），之后为 0.5(1+cos(π·进度))；
  - `src/engine/trainer.py`：每个 epoch 结束时调用一次 `scheduler.step()`，没有梯度裁剪；
  - `src/models/vit_prompt/vit.py`：深层 prompt 每层一组，下一层换成新的一组；初始化范围 ±sqrt(6/(3·patch面积 + d))，插入前加 prompt dropout；
  - `src/models/vit_prompt/swin_transformer.py`：窗口注意力中同一组 prompt 复制到每个窗口；相对位置偏置在涉及 prompt 的行、列补 0；
  - `demo.ipynb`：按论文超参数做正式运行时，VPT-deep 使用 `MODEL.PROMPT.DROPOUT 0.1`。
- **PTSAM**（Piater et al., CVPRW 2025，没有公开代码）：决定 prompt 放在 SAM 的哪里。
  - 编码器每层一组 prompt，同层窗口共享；
  - 解码器输入 token 序列末尾加 prompt；
  - 保留输出 token 和 no-prompt embedding。
- **FedAvg**：McMahan et al. 与 shaoxiongji/federated-learning，与其他 SAM 方法相同。

## Prompt 的位置与实现（`network/SAM/sam_vpt.py`）

- **图像编码器（VPT-deep）**：
  - 12 个 block 各有一组 8×768 的 prompt，在该层输入端与图像 token 一起经过 norm1 和冻结的 qkv；
  - 8 个窗口注意力层中，同一组 prompt 复制到每个 14×14 窗口（含补零的窗口）；4 个全局注意力层每张图接一份；
  - 图像 token 之间照常加 SAM 分解的相对位置偏置，涉及 prompt 的位置偏置为 0，与 VPT 官方 Swin 实现一致。
- **等价的简化计算**：本层输出的 prompt 会被下一层的新 prompt 替换，最后一层之后也被丢弃，所以只计算 prompt 的 key、value，不计算它们的 query、残差和 MLP，结果与 VPT-deep 完全相同。测试中与官方写法（prompt 拼进每个窗口、偏置补 0、丢弃 prompt 输出）逐元素对照一致。
- **掩码解码器**：
  - 一组 8×256 的 prompt 接在解码器输入 token 序列末尾，也就是零提示时为空的稀疏提示位置：`tokens = [IoU token, 4 个 mask token, prompt]`；
  - 稠密提示仍为预训练的 no_mask_embed。prompt 在双向 Transformer 中同时充当自身的位置编码，与 SAM 处理稀疏提示的方式相同。
- **冻结范围**：SAM 的三个组件全部冻结，只训练编码器 12 组 prompt、解码器 prompt 和两类输出头。

## 实际配置

| 参数 | 值 | 来源 |
|---|---|---|
| 编码器每层 prompt 数 | 8（×12 层，768 维） | Prompt 范式各方法统一取 8（用户定），即 PTSAM 在 SAM 上的设置；VPT 按数据集选，仓库默认 5 |
| 解码器 prompt 数 | 8（256 维） | 同上，PTSAM 的 2,048 个参数；VPT 没有解码器 prompt |
| 初始化 | Xavier 均匀分布：编码器 ±0.0625（d=768），解码器 ±0.0765（d=256） | VPT 公式；解码器沿用同一公式 |
| prompt dropout | 编码器 0.1；解码器不加 | 论文附录 A.1、demo 正式运行（VPT-deep） |
| 优化器 | SGD，lr=0.01，momentum=0.9，wd=1e-4；输出头 bias 不做 weight decay | 官方默认配置 |
| 学习率日程 | 按轮（=本地 epoch）更新：前 10 轮从 0 线性升到 1 倍，第 1 轮为 0；之后余弦衰减，到第 200 轮为 0 | `WarmupCosineSchedule`；终点取本 benchmark 的最大轮数 |
| 梯度裁剪 | 无 | 官方 |
| 优化器状态 | 每个客户端每轮新建 | federated-learning；与其他 SAM 方法一致 |
| 聚合 | 编码器各层 prompt、解码器 prompt、输出头分别按可见客户端训练样本数加权平均后广播，P=G | FedAvg 论文 |
| 精度 / batch / 轮数 / 损失 | FP32（关 TF32）/ 4 / 最多 200 轮，每轮 1 个本地 epoch / Dice+BCE | 本 benchmark（官方为 batch 128、100 个 epoch、交叉熵） |

### 超参数取值的说明

- **学习率和 weight decay**：VPT 没有一个通用的 lr，官方做法是对每个数据集在验证集上网格搜索。这里不做搜索，直接用仓库默认值：`config.py` 的 `BASE_LR=0.01` 和 `base-prompt.yaml` 的 `WEIGHT_DECAY=1e-4`，即直接运行 `train.py` 时生效的值。按论文的线性缩放规则，batch 4 时 lr 0.01 相当于 base lr 0.64（=0.01×256/4），落在论文 VPT 的搜索范围 {0.05…50} 之内。如需调整，只能用可见客户端的验证集。
- **prompt 数**：VPT 把每层 prompt 数当作按数据集调的超参数，仓库默认 5 只是兜底。Prompt 范式的三个方法（G：FedVPT，P：FedPGP，U：TRIP）共用同一套 prompt，每层 prompt 数统一取 PTSAM 在 SAM 上用的 8，作用与 LoRA 范式统一的总秩 16 相同：三列的差别只来自联邦算法，不混入容量差异。
- **prompt dropout**：`config.py` 默认 0，demo 中一个 p=50 的示例命令也写 0；论文正文和 demo 按论文超参数的正式运行命令都是 0.1。这里按论文对 VPT-deep 的设定取 0.1。
- **学习率日程的终点**：官方共训练 100 个 epoch。这里每轮本地训练 1 个 epoch，余弦的终点取本 benchmark 的最大轮数 200，warmup 仍为官方的 10 个 epoch，即前 10 轮。
  - 与官方第 0 个 epoch 一样，第 1 轮的学习率为 0，这一轮不更新参数；
  - 早停最早在第 50 轮之后发生，此时学习率仍接近上限。

## 效率

- **Params**：75,786（编码器 73,728，解码器 2,048，输出头 10），显示为 0.076M(0.08%)。不足 0.1M 时保留三位小数。
- **通信**：每轮每个可见客户端上传、下载全部 prompt 和输出头，约 0.29 MiB；三个可见客户端每轮约 1.73 MiB。
- **显存**：GPU 冒烟测试（当时每层 5 个 prompt）中客户端训练峰值为 29.20 GiB，与 FedAvg + LoRA 的 29.22 GiB 相当；改为 8 个后每个窗口只多 3 个 key，影响可以忽略。虽然只训练 prompt，梯度仍要反传过整个冻结的编码器。

## 输出与运行

结果写在 `result/SAM/fedvpt_sam/`，文件与其他 SAM 方法相同。

```bash
SAM_PYTHON=/public/xingyuezhao/miniconda3/envs/fedfms/bin/python \
bash run_sam_benchmark.sh <GPU_IDS> fedvpt_sam all
```

## 验证

`tests/test_sam_vpt.py`：
- **注意力**：带 prompt 的注意力与 VPT 官方写法逐元素一致，窗口注意力和全局注意力两种情况都对照过。官方写法是 prompt 拼进每个窗口的序列、相对位置偏置补 0、丢弃 prompt 输出。
- **block**：整个 block 与官方顺序一致，即 prompt 与图像 token 一起过 norm1、各窗口共享同一组 prompt；测试中 16×16 的输入补零后切成 16 个窗口。
- **初始化与 dropout**：初始化范围符合公式；dropout 只在训练时生效。
- **注入后的模型**：
  - 只有 12 组编码器 prompt、解码器 prompt 和输出头可训练，它们都拿到梯度，冻结参数没有梯度；
  - 解码器收到的稀疏提示正是这组 prompt，稠密提示仍为 no_mask_embed；
  - 真实 ViT-B 结构下（每层 8 个、解码器 8 个）可训练参数为 75,786。
- **配方**：SGD 参数分组；第 1 轮学习率为 0、参数不变；warmup 与余弦的取值正确；每个张量按样本数 3:1 加权聚合；冻结权重不变；通信为全部可训练参数；P=G。
- **主循环**：最佳轮保存与早停分开（与 `tests/test_sam_main.py` 共用同一组断言）；中断后续训与一次跑完的结果一致。
- **配置**：prompt 相关参数进入续训指纹；其他方法的指纹不受影响。

GPU 冒烟测试（`--smoke`，3 轮，真实 SAM 权重，batch 4）中训练、评估、存档都正常完成，warmup 结束后训练损失下降。它只验证流程，不代表正式结果。
