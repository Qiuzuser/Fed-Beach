# Selective Layer FT：冻结文本的 BiomedCLIP 适配

当前双骨干ISIC实验使用[统一Selective框架](CLIP_UNIFIED_SELECTIVE.md)：`main_clip.py --alg lastkblocks`，
FP32、公共整图缩放/增强、冻结预训练温度、逐轮重建AdamW、连续余弦、G_val每轮选模。
以下SGD、旧模板/预处理、BF16和5/8验证设置描述历史入口，不作为当前统一实验配方。

## 来源和复现边界

- 论文：Sun et al., *Exploring Selective Layer Fine-Tuning in Federated Learning*，
  [arXiv:2408.15600](https://arxiv.org/abs/2408.15600)，本地 PDF 为
  `/data/zlh/thesis/CLIP/Selective Layer FT.pdf`（v3，2024-11-26）。
- [官方仓库](https://github.com/hiyuchang/fed_sel_tune)，本地
  `/data/zlh/code/CLIP/fed_sel_tune`，核对 commit `66f07d3`。
- 核心依据：论文 §3、Algorithm 1、式 (3)–(5)、§4.2 的 P1 和 Appendix B.2/Table 4；
  官方 `src/client.py`、`src/server.py`、`src/helpers/{args,config,util}.py`。

原项目 `lastkblocks` 为固定末尾 4 个 block 中的 Attention/MLP 加 AdamW，
对应一种固定选层基线，不是官方 `strategy=pro` 的动态选层方法。
现在保留 CLI 标识 `lastkblocks` 和模型标识 `biomedclip_lastkblocks`，
实现每个客户端的梯度评分、服务器联合选层、选择层本地 SGD 和逐层聚合。
论文中建议标注 **Selective Layer FT†**，并说明以下迁移约束。

官方 CLIP 路径使用视觉编码器和可学习分类头，且 `CLIP_CONFIG.common_layers`
让末端 `ln_post`、视觉投影和分类头始终参与更新。这与本 benchmark 的约束不同：

| 部位 | 当前行为 |
|---|---|
| 视觉 Transformer Blocks | 唯一候选集合；被选中的整个 block 的原始参数参与 SGD，包括 Attention、MLP 和块内 LayerNorm |
| Patch Embedding、位置/类别嵌入、块外归一化 | 冻结 |
| 最终视觉投影 | 冻结 |
| 文本编码器、文本投影、logit scale | 冻结；文本塔在 eval + no_grad 下生成固定特征，之后不常驻客户端 |
| 类别提示词 | 固定 `This is a dermoscopic image of {class_name}.`；无新增可训练分类头 |

冻结模块保持 eval；选中 block 在本地训练时为 train。COVIDXR 按客户端类别及顺序
生成固定文本特征；服务器评估不同客户端时临时切换类别，结束后恢复。
G/P/U 都使用 BACC。方法没有私有参数，广播后各可见客户端与服务器参数相同，
因此相同数据和类别下 G=P，符合 benchmark 的 P 定义。

## 默认配置

| 项目 | 当前值 | 依据 |
|---|---|---|
| 优化器 | SGD | 官方 `Client.__init__` |
| 学习率 | 0.01 | 官方 `local_lr`，论文 Table 4 两个图像任务 |
| momentum / weight decay | 0 / 0 | 官方 SGD 未设置这两项，使用 PyTorch 默认值 |
| 学习率衰减 | 无，`sel_lr_decay=1` | 官方默认 `lr_decay=1` |
| 每客户端选层预算 | 1 个 block | 官方 `n_layers=1, n_layers_inc=0`；`--sel_layers` 控制 |
| 一致性系数 λ | 10 | 论文 DomainNet 配置；官方裸 CLI 默认是 0，论文 CIFAR-10 是 1000 |
| 重新选层频率 | 每轮，`sel_gap=1` | 官方默认 |
| 梯度探测 batch | 全部可见客户端本地训练 batch，`sel_batch=-1` | 官方默认；论文文字举例为一个 batch |
| 输入处理 | bicubic resize 224 + center crop + BiomedCLIP 原始 mean/std | 官方 CLIP 处理几何与当前基础模型配置 |
| 本地优化 | 1 epoch | benchmark 统一预算；论文 DomainNet 为 1 个 mini-batch step |
| 最大通信轮数 / batch | 200 / 32 | benchmark 统一预算；论文图像 batch 为 64 |
| 精度 | 非量化、BF16 autocast、FP32 参数和损失 | benchmark 协议 |
| 选 checkpoint | 可见验证集 X=(G_val+P_val)/2 严格最大 | benchmark 协议 |
| 验证 / patience / 最少轮数 | 5 / 8 / 50，min_delta=0.001 只控制早停 | benchmark 协议 |
| 最新 checkpoint | 每 10 轮、最后一轮或早停时 | 四个启动脚本；验证创新高另存最佳 checkpoint |

λ=10 是采用论文的域偏移任务配置，不表示它已在医学任务上调参至最优。
`--sel_balance 0` 可以选择官方裸 CLI 的无一致性惩罚设置。
`--sel_client_budgets` 可显式传入每个客户端的预算（包含留出槽位，但该槽位不参与选层）。
`--last_k` 仅保留为 `--sel_layers` 的兼容别名，**不再表示末尾 K 层**。

## 选层和联邦更新

1. 每轮从上一轮全局模型出发，仅对可见客户端的训练集进行梯度探测。
   探测时临时为所有候选 block 求梯度，但不执行 optimizer.step；
   分数为每个 batch 中该 block 梯度平方和的累加。每个 batch 清空旧梯度。
2. 服务器采用官方代码目标：
   `max Σ_i,k score[i,k] x[i,k] - λ Σ_i<j,k (x[i,k]-x[j,k])²`，
   `x` 为二进制，且每客户端所选 block 数不超过预算。
   使用 SciPy >= 1.9 的 HiGHS MILP 对二进制不一致项作等价线性化，
   代替官方 ECOS_BB；不是贪心近似。求解失败会报错，不静默换算法。
   与官方一样，若预算有剩余，按客户端局部重要性补齐，严格止于预算。
3. 仅选中层执行真正的逐 mini-batch SGD。
4. 每个 block 只在选择了该 block 的可见客户端之间聚合，
   权重是各客户端训练样本数除以这些选择客户端的训练样本总数。
   所有客户端均未选择的 block 保留上一轮全局值。
5. 将本轮更新 block 的并集广播给所有可见客户端。
   未选该层的客户端也需要更新它，才能在下一轮从相同全局模型前向及探测。
   留出客户端不提供梯度、权重、样本数或参数。

原始参数平均与论文的更新量聚合在相同起点、无动量 SGD 下等价。
支持非连续选层和不同客户端选择不同层，不再依赖第一个客户端的参数键。

论文 P1 排版为 `||m_i-m_j||_1²`；发布代码实际使用
`Σ_k (m_ik-m_jk)²`，一般情况下二者不同。本实现采用上述**发布代码的目标**，
不能声称与 P1 字面公式完全相同。全量 batch 探测也属于代码默认选择，
其分数尺度和开销不同于单 batch 探测，修改 `sel_batch` 时应同时披露 λ。

## 发布代码中的明确修正

- 官方 `_forward_pass` 在收集梯度后先 `zero_grad()` 再 `step()`，导致本地
  mini-batch 之间没有执行论文式 (3) 的连续更新；服务器仍会使用收集的梯度更新，
  但不等于预期的多步本地 SGD。本实现先更新再清梯度。
- 官方 `norm` 探测分支没有逐 batch 清梯度，累加的是累计梯度的平方范数。
  本实现采用独立 stochastic batch 梯度的平方范数累加，并清除探测残留梯度。
- 官方 `aggregation` 先用第一个客户端上传的键过滤，可能漏掉其他客户端独自选择的层。
  本实现对选择层并集逐层聚合。
- 官方预算补齐条件为 `cost_i > budget`，可能多选一层；改为到达预算立即停止。

这些修正及块外模块冻结都已进入 checkpoint 配置指纹。它们不是无差别运行官方
release 的声明；本实现复现核心动态选层机制，并明确处理代码缺陷和 benchmark 适配。

## 效率和记录口径

默认一个 block 有 **7,087,872** 个优化参数，完整 BiomedCLIP 分母为
**195,902,721**，因此 Params 约为 **7.09M (3.62%)**。
选层探测会对全部候选 block 求梯度；这里的 Params 表示实际参与 SGD 的参数预算，
不表示梯度探测只处理这些参数，也不表示本方法拥有和同参数量 Adapter 相同的计算/显存。

Comm 累计到实际停止轮：上传各客户端选中 block 的参数；向每个可见客户端下发
本轮变化 block 的并集；重新选层时额外计入每客户端 12 个 FP32 分数的上传和
所选 block 的 int64 索引下发。参数按实际 dtype 的张量字节数计量，当前为 FP32。
排除初始化骨干分发、集中评估模型分发、验证/测试指标、序列化和网络协议开销；
这是单进程模拟中的协议字节估算，不是网络实测值。

训练显存包含梯度探测和本地 SGD 两阶段，取各客户端峰值最大值，扣除同进程
其他常驻模型；不含 reserved cache 和评估显存。探测时间与样本数单独记录，
不能把一个优化 epoch 解读成没有额外探测开销。

四个 CLIP 启动脚本均开启详细记录。除公共的 config、训练/评估 CSV、loss 图、
结果与权重外，`*_algorithm_rounds.jsonl` 逐轮保存每客户端选择的 block、预算、
梯度分数、探测 batch/样本数/耗时和通信字节。block 编号从 0 开始，轮号从 1 开始。
优化器配置列出候选参数总数及初始 active 参数数，实际每轮选择以 JSONL 为准。
checkpoint 保存选择状态及轮次，恢复时校验配方、预算与可见训练样本数。

历史固定末尾层结果仍是旧实验，不能改名为这次修正后的结果；其 checkpoint
不能续训成当前方法。重新实验请使用新输出目录，例如：

```bash
CLIP_DATA_ROOT=/data/zlh/datasets \
CLIP_SAVE_DIR=/data/zlh/code/Fed-Beach/CLIP_new/ISIC_SelectiveLayer_v1 \
bash tools/clip/run_isic_legacy_benchmark.sh 0 lastkblocks all
```

## 验证范围

`tests/test_clip_selective_layer.py` 验证参数范围、与穷举相符的联合选层目标、
独立 batch 梯度探测、真实逐 batch SGD、按层样本加权、其他客户端独选层、
留出域隔离、通信字节、恢复与连续训练一致、G=P 及实际入口记录。

另以缓存的真实 BiomedCLIP 在空闲 GPU 做了 BF16 小规模验证：两个可见客户端，
每客户端 4 张合成输入、batch=2、1 个 probe batch、1 个训练 epoch。
12 个候选 block 中选出 block 10，仅该 block 的 12 个参数张量变化（含两组 LayerNorm），
探测不改参数、文本缓存和冻结部位不变、聚合广播后一致，输出为 BF16 且 loss 有限。
这验证计算路径，不是医学数据集效果实验，也不是 batch=32 的正式效率结果。
