# FedSelect：原始视觉 Transformer 参数的 CLIP 适配

## 核对来源与范围

- Tamirisa et al., *FedSelect: Personalized Federated Learning with Customized Selection of
  Parameters for Fine-Tuning*, CVPR 2024，[论文](https://arxiv.org/abs/2404.02478)。
  本地：`/data/zlh/thesis/CLIP/FedSelect.pdf`。
- [官方仓库](https://github.com/lapisrocks/fedselect)，本地：
  `/data/zlh/code/CLIP/fedselect`，commit `0949f8a50aa5f2efe342e3674573a6468d84a45b`。
- 依据：论文 §4.2–4.5、Algorithm 1–3、§5.1；代码
  `fedselect.py::train_personalized/fedselect_algorithm`、
  `pflopt/optimizers.py::MaskLocalAltSGD/local_alt`、
  `lottery_ticket.py::get_mask_from_delta`、`broadcast.py`、`utils/options.py`。

旧实现实际上在新增 CLIP-Adapter 上做掩码划分，与本 benchmark 的 Selective 范围不符；
其逐 mini-batch 切换优化方向也不等同于官方完整两阶段 LocalAlt。
现在的 `--alg fedselect --model biomedclip_fedselect` 直接作用于视觉 Transformer Blocks
原始参数，不再创建 Adapter。建议论文命名为 **FedSelect†**，脚注明确以下基础模型与训练预算适配。

| 部位 | 当前行为 |
|---|---|
| 视觉 Transformer Blocks | 全部原始 Attention、MLP、块内 LayerNorm 参数，逐元素划分为共享/私有 |
| 文本编码器、文本投影 | 冻结，eval + no_grad 生成固定文本特征，之后不常驻客户端 |
| 视觉 Patch Embedding、位置与类别嵌入 | 冻结 |
| 块外归一化、最终视觉投影、logit scale | 冻结 |
| 类别文本 | 固定 `a photo of a {name}.`；不训练 Prompt 或新分类头 |

官方基础模型为 ResNet-18；本项目改为固定文本分类的 BiomedCLIP，属于迁移适配。
只让原始 blocks 保持训练模式，其余冻结模块为 eval。COVIDXR 按客户端类别和顺序重建固定
文本缓存，服务器临时切换类别后恢复，掩码和主干不随类别切换改变。
图像统一采用 BiomedCLIP 的 bicubic resize/center crop 224 和原始 CLIP mean/std；
未照搬官方 CIFAR 的 32×32 crop/ImageNet normalization。

## 优化器、超参数和训练预算

| 参数 | 当前默认值 | 官方依据/适配 |
|---|---|---|
| 优化器 | MaskLocalAltSGD | 官方 `pflopt/optimizers.py` |
| 学习率 | 0.05 | 官方 `utils/options.py::lr`；共享/私有相同 |
| momentum / weight decay | 0 / 0 | 官方自定义 SGD 不使用动量或权重衰减 |
| 学习率日程 | 恒定 | 发布代码没有 scheduler |
| 优化器生命周期 | 每通信轮重建，初始为私有阶段 | 官方 `train_personalized` |
| 梯度裁剪 | 默认关闭；`--fedselect_clip_grad` 开启时 max_norm=3.5 | 官方 `clipgradnorm` 默认 False |
| 私有化比例 p | 25% | 官方 `prune_percent=25`，每次对剩余共享 weight 的变化量取阈值 |
| 私有化停止阈值 α | 80% | 官方 `prune_target=80`；不是严格上限，见下文 |
| 更新掩码间隔 | 3 轮 | 官方 `lth_epoch_iters=3`，零起始轮号非零且整除时更新 |
| LocalAlt cycles / round | 1（`la_epochs=1, wk_iters=1`） | benchmark 缩短循环数；发布 CLI 默认 la_epochs=15，论文 §5.1 写本地训练 epochs=3 |
| 实际本地数据遍历 | 每轮 **2 遍**：私有阶段 1 遍＋共享阶段 1 遍 | 保留 Algorithm 2/官方 LocalAlt 核心流程 |
| batch | 32 | benchmark；官方实际 loader 使用 `local_bs=32`，另一个 batch_size=60 默认项没有用于该训练 loader |
| 最多通信轮数 | 200 | benchmark；论文多数任务也是 200，OfficeHome 为30；发布 CLI 示例默认 com_rounds=4 |
| 精度 | 非量化、BF16 autocast、FP32 参数及 CE loss | benchmark |
| 验证及保存 | 每5轮验证，patience8，最少50轮；每10轮最新checkpoint，验证X严格创新高另存最佳 | benchmark |

这是保留官方 LocalAlt 的版本，因此**不能再写所有方法每轮都只遍历一次数据**。
`la_epochs` 计的是完整 LocalAlt 循环：设为 15 会实际遍历 30 次，而不是 15 次。
入口拒绝 `wk_iters != 1`，避免外层与内层重复放大训练预算；需要改变循环数时仅使用 `la_epochs`。
首次掩码全零时，私有阶段仍按官方执行前后向，但不改变参数；共享阶段执行普通 SGD。
学习率 0.05 是发布代码默认值，不等于医学 CLIP 上经过验证集搜索得到的最佳值。

## 掩码和聚合的准确语义

掩码 0 表示共享，1 表示私有。FedSelect 选择的是**参数是否私有化**，而非将其他参数永久冻结：
私有阶段只更新 mask=1，共享阶段只更新 mask=0，两者合计覆盖全部候选 blocks。

每个通信轮的流程为：

1. 保存本轮训练/聚合使用的旧掩码，创建新的 masked SGD，先私有、后共享各遍历完整训练集。
2. 第 4、7、10… 个通信轮末更新掩码（对应官方零起始 round=3、6、9…）。
   以本次本地训练后参数减去上次掩码更新时的本地参数，取绝对变化量。
   新掩码只用于下一轮；第一次差值参考为初始模型。
3. 每个共享参数位置，仅在该位置 mask=0 的可见客户端之间**等权平均**，不是按样本数加权。
   本轮聚合使用旧掩码，因此刚被提升为私有的位置仍参加本轮共享聚合；与发布代码一致。
4. 将全局共享值广播到每个可见客户端的旧 mask=0 位置；旧 mask=1 位置保持本地值。
   留出客户端完全不参加训练、掩码更新、聚合或通信。

发布代码的选参细节保留如下：

- 按单个名称含 `weight` 的张量取百分位阈值，不做整个模型统一 top-k。
  Attention/MLP/LayerNorm 的 weight 都适用；bias 保持共享并可在共享阶段更新。
- 使用 `round((1-p) * 剩余共享数)` 对排序结果取阈值，包含所有达到阈值的并列项。
  因此实际提升比例可能超过 25%，尤其变化量并列为零时。
- 只在更新前检查私有比例是否 `> α`；一次更新可能越过 80%，不会裁剪回严格80%。
  还保留了官方 PyTorch FP32 比较的边界舍入行为。
- 对空候选集和极小张量中越界的 percentile 索引做保护；这是避免崩溃的修正。
- 修复官方优化器在某参数 `grad=None` 时后续 mask 索引错位的问题。

## G/P/U 模型及论文差异

P 使用聚合、广播后的客户端模型，保留官方定义的私有位置。所有 P/G/U 均按 BACC 评价，
X=(G_val+P_val)/2 只用可见验证集选 checkpoint，测试 O 不参与选轮。

G/U 使用服务器共享聚合模型：若某个候选位置对所有可见客户端均为私有，服务器该位置为 **0**，
符合 Algorithm 1 的零初始化累加器和官方 `add_server_weights/div_server_weights`。
不额外收集私有值，也不使用留出客户端参数补齐。其余冻结部位保持预训练值。
这种服务器模型可能没有完整的个性化表达能力；原文主要评价个性化模型，不能把新增的 G/U
评价宣称为论文原生的零样本域泛化协议。

发布代码在最后一轮跳过聚合/广播，而且在广播前评价客户端；本 benchmark 按用户定义，
**每轮（包括最终轮）先聚合、广播，再评价 G/P/U**。这是评估协议适配，不是发布脚本原样运行。
论文算法概述与代码在选择间隔、逐张量软阈值等细节上也不完全相同；本实现明确采用上述发布代码行为。

## Params、通信与显存

真实 BiomedCLIP 12 个 blocks 的共享＋私有候选参数合计 **85,054,464**，
完整双塔参考模型参数为 **195,902,721**，主表 Params 为 **85.05M (43.42%)**。
掩码私有化比例不是可训练参数比例，不能仅把私有子集算进 Params。
它也不是低参数 Adapter 或 LoRA，计算量、显存和通信均需按实际运行记录。

通信累计到实际停止轮，按以下协议估算：

- 每客户端上传本轮旧 mask=0 的 FP32 参数值，并上传全候选位置的 bool 掩码（每项1字节）。
- 下发该客户端 mask=0 位置的全局值；客户端已有自己的 mask，不重复下载 mask。
- 不传私有值、冻结骨干和文本缓存；留出客户端通信为0。
- 排除初始化分发、集中评估分发、指标、序列化字段和真实网络协议开销。

这是共享值稀疏交换的逻辑字节估算，未实现真实网络传输/压缩；不能套用未经测量的网络流量结论。
bool 掩码改变存储精度而不改变二进制含义；不同于官方浮点掩码的内存表示，已进入配置指纹。
掩码和用于 delta 的候选参数快照保存在 CPU，避免每客户端在 GPU 额外常驻 int64 掩码或完整骨干快照。
CPU 存储和传输耗时属于实际实现，但不计为 GPU 显存；训练峰值包括两阶段前后向及相应 GPU 临时张量。

## 输出、恢复与验证

四个 CLIP 启动脚本均开启详细记录。保存 config、分割清单、源码快照、训练和评估 CSV、
private/shared/total loss 曲线、G/P/U/O、效率结果、最佳/最新权重。
`*_algorithm_rounds.jsonl` 逐轮记录两阶段 loss、实际 batch/样本数/数据遍历次数，
本轮与下一轮掩码的共享/私有参数数，以及各客户端上下行字节数。
完整二进制掩码和 delta 参考张量包含在 checkpoint 的 selection_state 中。

恢复会校验原始 blocks 范围、训练配方、标签、数据规模、轮次、掩码和参考参数。
旧 Adapter/逐 batch 轮换的 checkpoint 不兼容，也不能把其历史结果改称修正后的方法结果。
请使用新的输出目录，例如（仅示例，本轮没有启动正式实验）：

```bash
CLIP_DATA_ROOT=/data/zlh/datasets \
CLIP_SAVE_DIR=/data/zlh/code/Fed-Beach/CLIP_new/ISIC_FedSelect_blocks_v1 \
bash run_isic_benchmark.sh 0 fedselect all
```

`tests/test_clip_fedselect.py` 包含11项检查。在本机直接导入官方优化器、LocalAlt、
掩码选择和广播函数进行 CPU 数值对照；另测原始参数范围、grad=None索引、留出域隔离、
第4轮掩码更新的生效时点、私有值保留、通信、断点恢复、异构类别和实际入口记录。
官方仓库不在本机时，仅对应3项外部源码对照测试会跳过，其余测试仍可运行。

真实缓存 BiomedCLIP 的 BF16 smoke test 使用两个可见客户端、batch=2、每客户端2张合成图像，
按默认 lr=0.05、间隔3完成5轮：第4轮产生约25%的私有 weight，第5轮实际使用；
144个候选参数张量发生更新，冻结部位及文本缓存不变，广播不覆盖私有值，loss均有限。
该检查验证实际计算路径，不代表医学数据效果、收敛性或 batch=32 的正式效率。
