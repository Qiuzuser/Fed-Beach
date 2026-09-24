# Selective Layer FT-LLaVA†

入口为 `selectivelayer_vlm`。这是将动态选层方法适配至 LLaVA-Med/Mistral-7B
的联邦 VQA 实现，论文中应保留 †，不应称为作者发布的原生 LLaVA 算法。
当前方法动态选择原始Decoder Blocks；退出清单的固定前层训练和旧梯度筛选实现已移至
[历史归档](../archive/retired_vlm_20260925/README.md)，不再作为可运行入口。

## 来源与训练位置

- 论文：*Exploring Selective Layer Fine-Tuning in Federated Learning*，
  [arXiv:2408.15600](https://arxiv.org/abs/2408.15600)，本地
  `/data/zlh/thesis/CLIP/Selective Layer FT.pdf`。依据为 Algorithm 1、§3–4.2
  和 Appendix B.2/Table 4。
- [官方代码](https://github.com/hiyuchang/fed_sel_tune)，本地
  `/data/zlh/code/CLIP/fed_sel_tune`，commit
  `66f07d374cce65e3ba29bbd460e6b570efe2199f`。
  主要对应 `src/client.py`、`src/server.py` 和 `src/helpers/{args,config,util}.py`
  的 `strategy=pro, metric=diff`。
- 用户参考图 `/data/zlh/reference/image.png`：冻结 CLIP，Projector 全参数
  FedAvg，依据本地梯度与服务器一致性约束选择 Mistral Decoder Blocks。

| 部位 | 行为 |
|---|---|
| CLIP Vision Encoder | 完全冻结，eval 模式 |
| mm_projector | 完整训练；所有可见客户端按训练问答数聚合，不占选层预算 |
| Mistral Decoder Blocks | 原始完整 Block 为候选，包括 Attention、FFN、块内 RMSNorm；仅选中 Block 执行 SGD |
| Token Embedding、末端 RMSNorm、lm_head | 冻结 |
| LoRA、Adapter、Prompt | 不添加 |

冻结层保留梯度传播，以便更新其前方选中的层和 Projector。训练损失为回答 token
的 causal CE，图像、问题和 padding 不作预测标签。梯度检查点重算可启用，冻结
CLIP 和未选中模块保持 eval。模型不量化，权重和前向为 BF16，SGD 算术及聚合为 FP32。
官方分类头/common layers 在此映射为完整 Projector，不额外训练分类头。

## 默认超参数

| 参数 | 默认值 | 来源 |
|---|---|---|
| Optimizer / lr | SGD / 0.01 | 仓库 `Client.__init__`、`local_lr` |
| Momentum / weight decay | 0 / 0 | 仓库 SGD 默认值 |
| Warmup / 梯度裁剪 | 无 / 无 | 仓库；遇到非有限梯度会报错 |
| lr decay / step | 1 / 1 | 仓库；默认常数学习率 |
| 每客户端预算 | 1 个 Block | 仓库 `n_layers=1, n_layers_inc=0` |
| λ (`sel_balance`) | 0 | 仓库裸 CLI 默认；此值关闭一致性惩罚 |
| 重新选层间隔 | 每轮 (`sel_gap=1`) | 仓库默认；-1 表示只选一次 |
| 梯度评分 batch | 全部训练 batch (`sel_batch=-1`) | 仓库默认；可显式限制为正整数 |
| 最大轮数 / 本地 epoch / batch | 200 / 1 / 16 | 本项目统一 VLM 预算 |
| 评估 / patience / 最少轮数 | 5 / 8 / 50 | 本项目验证选模协议 |

**仓库默认值与论文 QA 设置不同。** Table 4 的 LLaMA-2-7B QA 使用 lr=2e-5、
λ=5；这里按用户要求采用仓库默认 lr=0.01、λ=0，不声称这些默认值已在医学 VQA
上调参最优。λ=0 等价于各客户端独立选取预算内最高分层；需要一致性约束时显式
指定非零 `--sel_balance`。图中的联合调节机制已实现，不能将 λ=0 的运行描述为
启用了该惩罚。改变探测 batch 数会改变分数尺度，须同时记录 λ。

学习率规则为 `lr * sel_lr_decay ** (zero_based_round // sel_lr_decay_step)`。
无动量 SGD 没有跨轮历史，重新创建优化器与源码复用它等价。
`--sel_client_budgets` 可按 SLAKE 客户端顺序指定不同预算，必须与可见客户端数一致。

## 一轮训练与联邦聚合

1. 所有可见客户端从同一轮开始的全局权重出发，在本地训练数据上探测梯度，不更新
   权重。每个 batch 独立清梯度，层分数为各 batch 的梯度 L2 范数平方之和。
2. 服务器联合求解二进制选层：
   `max Σ score[i,l]*x[i,l] − λ Σ_i<j,l (x[i,l]−x[j,l])²`，每客户端有层数预算。
   复用 SciPy/HiGHS MILP（SciPy >= 1.9）等价求解；未用足预算时按本地分数补齐，
   到预算即停止。求解失败直接报错。
3. 每个客户端只更新选中 Blocks 与完整 Projector，执行一遍本地训练数据。
4. 每个 Block 只在选择该 Block 的客户端间按训练问答数加权。Projector 在所有
   可见客户端间按训练问答数加权；无人选择的 Block 保留上一轮全局值。
5. 将更新 Blocks 的并集与 Projector 广播给所有可见客户端，即使某客户端本轮
   未选择其中某一层，也接收其全局更新。无私有模型参数。

G/P 使用相同广播权重，同一输入下 G=P；U 使用全局模型。只有 SLAKE 训练数据
用于梯度评分和本地优化，验证 X=(G_val+P_val)/2 选模；VQA-RAD 不参与筛选、
训练、调参或选模。性能指标沿用 VLM 的 normalized exact match。

本实现采用发布代码的逐元素平方差目标，论文 P1 印出的平方 L1 范数一般不与之
等价。另修复源码四处问题：探测时累计旧梯度、本地先清梯度再 step、仅按第一个
客户端的键聚合，以及补齐预算的 off-by-one。真正逐 batch SGD 后，平均参数与
相同起点下平均更新量等价。这些差异写入配置指纹，不声称逐行复刻有缺陷的 release。

## 成本、checkpoint 与记录

默认 Mistral-7B 的单个 Block 为218,112,000参数，Projector 为20,979,712参数，
实际 SGD 预算合计约 **239.1M**；百分比分母为加载的完整 VLM。异构预算时主表
报告最大客户端值，逐客户端参数量另存。运行时按实际模型计数，上述数值对应
hidden4096、intermediate14336、32层、Projector1024→4096→4096。

**探测需要为全部32个候选 Blocks 求梯度**，候选参数连同 Projector 约7,000.6M。
默认每轮额外完整遍历一次训练集用于探测，再执行1个优化 epoch；不能把239.1M
的 SGD 参数预算等同于探测计算量或显存需求。探测耗时、batch/样本数单独记录，
探测及优化都进入客户端训练峰值显存统计，评估和生成不进入此项。

Comm 包括每客户端选中权重上传、更新层并集与 Projector 下发，以及重新选层时
每客户端32个FP32分数上传和选中层的int64索引下发。BF16下一个Block与Projector
上传约478.2MB/客户端/轮；若六客户端各选不同Block，下发并集约2.66GB/客户端/轮。
这是按实际 dtype 估算的协议负载，排除初始骨干分发、集中模拟评估分发、指标标量、
序列化和网络协议开销。结果记录累计至实际停止轮，最佳轮的快照另存checkpoint。

由于不同轮可能选择不同层，checkpoint 保存一份完整候选 Blocks 与 Projector
的累计全局权重（BF16约14GB），不会只存最后一轮选中层。客户端无私有权重，
不重复保存六份全模型。保存预算、选择结果、轮次、分数、SGD配置、随机状态和
通信/显存累计值；恢复校验配方、预算及训练数据数量。此独立入口不兼容旧固定层
或 FedSelect checkpoint。VLM统一每10轮保存latest，正常结束或早停时补存；每5轮及最后一轮验证，X创新高保存best。

`*_algorithm_rounds.jsonl` 每轮记录选择层、预算、梯度分数、探测统计、本地loss
对应的训练batch/样本数/学习率、广播并集、上下行字节和各客户端Params。
Block编号从0开始，轮次从1开始。公共文件另存逐轮loss、loss图、G/P/U/O、
best/actual rounds、效率指标与配方（控制台、结果文本、checkpoint）。

## 使用与验证

使用仓库默认参数：

```bash
bash run_vlm_benchmark.sh 0 selectivelayer_vlm
```

复现论文 QA 的学习率和一致性系数选择（仍为本项目 LLaVA 适配）：

```bash
CUDA_VISIBLE_DEVICES=0 python main_vlm.py --alg selectivelayer_vlm \
  --lr 2e-5 --sel_balance 5 --save_path ./VLM_v3/selective_qa_recipe/
```

`tests/test_vlm_selective_layer.py` 检查梯度评分、联合目标与穷举一致性、真实SGD、
按层样本加权聚合、全局广播、精确通信量、G=P、入口配置和FP32/BF16断点续训。
`tests/test_vlm_selective_layer_integration.py` 使用真实小型CLIP+Mistral/LLaVA：
验证冻结边界、实际参数变化、重算一致性、全量候选状态恢复和缓存解码。
这些是CPU功能验证；尚未运行完整7B医学数据实验或测量其正式显存、耗时、效果。
