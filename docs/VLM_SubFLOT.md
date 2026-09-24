# SubFLOT‡-LLaVA†：结构化选择性微调适配

入口为 `subflot_vlm`。本实现依据用户重构 PDF 的第23–35页，把 SubFLOT 从
神经元剪枝改造成原始 Attention/MLP 模块的选择性微调。‡ 表示该结构化改造，
† 表示 LLaVA 医学 VQA 适配；不能称为作者发布的原版 SubFLOT 或原生 LLaVA 实现。
此前项目没有此方法；原有 Selective Layer FT 和 FedSelect 均不能替代它。

## 核对来源

- Jiang et al., *Submodel Extraction for Efficient and Personalized Federated
  Learning via Optimal Transport*，[论文](https://arxiv.org/abs/2604.06631)，本地
  `/data/zlh/thesis/VLM/SubFLOT‡-LLaVA†.pdf`，重点为 §3.2–3.4、式(3)–(9)、
  附录 Algorithm 1/2。
- [官方仓库](https://github.com/jiangz20/SubFLOT)，本地 `/data/zlh/code/VLM/SubFLOT`，
  commit `ca55bf34906931dc4abb6475a452c06371a24163`。
  核对 `main.py`、`SubFLOTClient.py`、`SubFLOTServer.py`、
  `system/optimizers/fedoptimizer.py`、`utils/{otfusion,ground_metric,pruner_utils}.py`。
- 用户设计：`/data/zlh/reference/1952e819-d284-405a-8b08-9ab59a14a0ac_Pami_实验重构.pdf`。
  第23页要求保持完整模型前向；24–25页规定 Attention/MLP 粒度及参数预算；
  26–30页规定历史代理、紧凑表示和OT差异；31–32页采用纯OT差异的预算背包；
  33–35页规定个性化下发、稀疏上传和按模块重叠聚合。

## 训练位置与完整流程

| 部分 | 当前处理 |
|---|---|
| CLIP Vision Encoder | 完全冻结，eval 模式 |
| mm_projector | 完整训练；所有可见客户端按训练问答数 FedAvg，不占 LLM 选择预算 |
| 每个 Decoder Block 的 self_attn | 一个原始参数候选，包括 Q/K/V/O |
| 每个 Decoder Block 的 mlp | 一个原始参数候选，包括 gate/up/down |
| 全部 RMSNorm、token embedding、lm_head | 冻结；不属于截图所定义的 Attention/MLP 候选 |
| 未选中的 Attention/MLP | 冻结，但继续参与完整前向和必要的反向梯度传递 |
| LoRA / Adapter / Prompt | 不添加 |

Mistral-7B 有32层、64个候选模块。冻结模块保持eval，仅选中的模块与Projector
进入train模式；支持激活检查点重算。模型与权重非量化、BF16；更新及聚合运算
用FP32。选层不探测梯度，不额外遍历客户端数据；服务器只处理已上传权重。

每轮流程如下：

1. 服务器已有全局权重和上次本地训练的稀疏历史。历史记录仅包含上轮选中的模块
   及其训练后权重；其余模块用上轮训练开始时的全局值作代理，不冒用当前全局值。
2. 在每个同名模块的紧凑表示上计算全局与历史代理之间的OT差异。
3. 在参数量上限内，精确求解最大OT差异之和的0/1背包，确定客户端的训练集合。
4. 选中模块的初始锚点为 `α*当前全局同名权重 + (1−α)*历史同名权重`。
   Projector直接采用全局值；其他LLM模块采用当前全局值。这里不置换神经元或head，
   也不把某层参数搬到另一层。OT用于选择评分；同名权重融合是结构化OTP的明确实现选择。
5. 客户端使用回答token CE和源码SAR更新执行1个本地epoch，仅上传选中模块和
   Projector权重及模块索引。权重相对于已知锚点可等价表示为更新量；本实现直接
   发送BF16权重，避免再量化一次BF16差值。
6. 每个模块只在本轮选择它的客户端间按训练问答数加权，无贡献者的模块保持旧值。
   Projector在所有可见客户端间加权。按第35页明确替换原版神经元级OTA。
7. 广播改变的全局模块并集及Projector，并基于新全局和本轮历史生成下一份个性化
   下发锚点。P使用这份聚合后的下发模型，它也直接作为下一轮训练起点。

G/U用规范的全局模型；P用全局底座叠加上述个性化锚点，不用聚合前本地模型。
因此P可以不同于G；所有训练参数都会上传，`private_params=0`不意味着不存在
个性化历史。SLAKE训练数据仅用于本地优化，完整可见验证X选模；VQA-RAD仅作为U，
不提供样本、标签、历史权重或统计用于选层、训练、调参及选模。

## OT、预算与初始化的具体定义

Attention按32个query heads取 `[||Q_h||F, ||K_kv(h)||F, ||V_kv(h)||F, ||O_h||F]`。
Mistral的GQA有8个KV heads，对每组4个query heads使用对应共享K/V，不将KV
误当作32个独立head。MLP按intermediate维度连续分32组，取gate/up的行组和
down的对应列组范数；小型测试模型的组数不超过其intermediate维度。

沿用源码的向量归一化 `z/(||z||+1e-9)`、平方欧氏距离、cost总和归一化、均匀
概率质量和EMD。每对同名模块拥有相同组数，因此线性指派给出均匀EMD的精确最优解，
无需引入POT；得分为匹配cost的均值，即总质量为1的耦合成本。全零cost直接记0，
修复源码除零情况。沿用的归一化使它成为相对结构差异，而非未经归一化的权重距离；
紧凑范数也会丢失部分权重信息，不应声称其等同于全参数OT。

预算 `B_k=floor(r_k * N_LLM)`，`N_LLM`包含完整原始Mistral参数，排除CLIP和
Projector；每个候选的成本是其真实参数数目。不能用“选8个模块”替代这个约束。
同构Mistral只有Attention和MLP两种模块成本，代码对各类型按分数排序，枚举
每种类型的选择数量，并取每个数量的最优前缀；这是精确0/1背包，无需将几十亿
参数展开为DP数组，也没有浮点MILP容差丢弃微小OT差异的问题。

初始化时全局与历史相同，OT差异均为0。先选最大可用参数量，再由固定的
`seed+client_id`生成顺序打破同分；这是明确补足的冷启动规则，不使用任何数据。
之后沿用同样的确定性同分处理，不增加截图第32页提到的可选global importance。

## 源码超参数与适配参数

| 参数 | 默认值 | 依据 |
|---|---|---|
| Optimizer | PerturbedGradientDescent，即无动量proximal SGD | 官方SAR训练分支 |
| lr | 0.01 | 官方 `local_learning_rate` |
| momentum / weight decay | 0 / 0 | 官方优化器没有这两项 |
| μ / dynamic_mu | 0.5 / True | 官方配置 |
| α (`subflot_mix_ratio`) | 0.5 | 官方全局/历史权重融合 |
| lr schedule | 无，`subflot_lr_decay=1` | 官方decay=False；若开启源码指数衰减，对应设置0.99 |
| warmup / clipping | 无 / 无 | 官方SAR训练分支 |
| LLM预算比例 | 0.05，各客户端相同 | 用户截图第34页5%示例；不是官方CNN剪枝率 |
| MLP统计组数 | 32 | 用户截图第29页 |
| 总轮数 / 本地epoch / batch | 200 / 1 / 16 | 本项目统一VLM协议，替代源码500/10/256 |
| seed | 0 | 本项目统一协议；官方默认42 |
| 验证 / patience / 最少轮数 | 5 / 8 / 50 | 本项目统一验证选模协议 |

有效SAR系数为 `μ_eff=μ*(1−实际选中LLM参数数/N_LLM)`；禁用dynamic_mu时为μ。
这是把原版神经元剪枝率ρ映射为本改造中未更新的LLM参数比例。Projector也接受
同一系数的锚点约束，符合源码对本地所有训练参数应用SAR的方式，但始终使用
全局Projector作为锚点并执行普通FedAvg。每轮锚点固定，不随batch更新。

源码实际更新为 `θ -= lr*(grad_CE + μ_eff*(θ−anchor))`，所以对应损失是
`CE + μ_eff/2 * ||θ−anchor||²`；论文式(7–8)没有这个1/2。本实现明确采用
**源码更新**，不会把不相等的两个系数声称为一致。按公式独立实现优化器，不复制
上游包含其他无关优化器的文件。源码无动量，重建优化器等价于复用，默认不保留
Adam等历史。只检查非有限更新，不做梯度裁剪。

## 成本、保存和结果记录

本地模型配置为hidden4096、intermediate14336、32层、32 query heads/8 KV heads：
Attention有41,943,040参数，MLP有176,160,768参数；LLM分母为7,241,732,096。
默认5%给出362,086,604的LLM参数预算，Projector另有20,979,712参数。
冷启动同分最大填充选择两个MLP，合计 **373.3M** 可训练参数；后续按OT分数变化，
例如8个Attention与两个MLP的实际参数量不同，逐轮记录实际值。
主表Params采用最近完成训练轮中最大客户端值，比例分母为完整VLM；每客户端、
每轮计数另存。P下发集合可能不同于刚训练的集合，两者在JSONL中分别记录。

这不是物理剪枝，完整7B骨干仍然驻留和前向；不能沿用原论文剪枝网络的模型大小、
推理加速或显存结论。服务器紧凑统计仍要读取参数，OT评分/融合/聚合的服务器
时间单独记录；客户端显存包括激活、选中参数梯度、BF16锚点和FP32更新临时量。
没有全候选梯度探测，但不等于可以仅凭可训练参数量估算训练显存。

通信计数包括：

- 初始下发：选中模块、Projector和int64模块索引。
- 每轮上传：各客户端选中模块与Projector权重，以及int64索引。
- 每轮下发：更新模块并集与Projector给所有客户端，再下发各自个性化模块锚点及索引。
  Projector不重复下发。客户端需要维护一致的全局底座，不能省略并集同步而仍宣称
  未选中参数使用当前全局值。因此**总下行量不能只按5%预算估计**。

OT统计在服务器从已有权重计算，没有额外客户端梯度/统计上传。以上按实际dtype
估算负载，排除初始完整预训练骨干分发、集中模拟评估分发、指标标量、序列化及
网络协议开销；不是实测网络流量。累计包含最终一次个性化下发，P所需通信未漏计。

checkpoint只保留一份完整候选全局权重、各客户端稀疏历史和稀疏下发锚点，
不复制六份完整7B模型。冻结部位从指定预训练模型重载。另存预算、掩码、OT分数、
优化器配置、轮次、随机数及通信/显存状态；不接受其他Selective方法的checkpoint。
沿用公共VLM规则：每10轮保存latest，正常结束或早停时补存；每5轮及最后一轮验证，X创新高保存best。

配置文件 `*_config.json` 包含来源与改造声明、全部优化配方、公共实验参数、
模块成本及客户端预算。`*_algorithm_rounds.jsonl` 每轮保存训练与下一次下发的
模块集合/分数、task/SAR/total loss、学习率、有效μ、样本数、客户端时间、服务器
时间和上下行字节。公共CSV、loss曲线、结果文本、best/actual rounds及G/P/U/O
沿用现有流程。轮号从1开始，模块路径中的层号从0开始。

## 运行与验证

```bash
bash run_vlm_benchmark.sh 0 subflot_vlm
```

改变结构化预算时使用独立结果目录，例如：

```bash
CUDA_VISIBLE_DEVICES=0 python main_vlm.py --alg subflot_vlm \
  --subflot_budget_ratio 0.03 --save_path ./VLM_v3/subflot_budget003/
```

也可通过 `--subflot_client_budgets` 按顺序指定六个可见客户端的预算比例。
预算必须能容纳至少一个完整候选模块。改变预算、μ、α等会改变checkpoint配置指纹。

`tests/test_vlm_subflot.py` 验证GQA统计、与穷举一致的EMD和预算求解、源码SAR
梯度、历史回退、加权聚合、广播后P、通信以及FP32/BF16精确续训。
`tests/test_vlm_subflot_integration.py` 使用真实小型CLIP+Mistral/LLaVA在CPU上
验证梯度与参数变化范围、重算一致性、两客户端训练/下发，以及缓存生成。
未启动完整7B实验，尚无该适配版的正式效果、耗时或峰值显存结果。
