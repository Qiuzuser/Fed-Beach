# FedAvg+GPS–SAM†：固定连接选择的联邦微调

> 当前双骨干统一范围、优化器与方法矩阵见 [Selective统一框架](SAM_UNIFIED_SELECTIVE.md)。

入口：`--alg fedavggps_sam --recipe unified`，实现版本`sam_fedavg_gps_v1`。
支持SAM ViT-B与MedSAM ViT-B，两个骨干分别进行Nuclei七域留一实验。
G/U使用共享模型，广播后P=G；U方向按可见客户端G_val选模和早停。

## 来源和明确的适配

- [Gradient-based Parameter Selection for Efficient Fine-Tuning](https://arxiv.org/abs/2312.10136)，CVPR 2024。
  本地论文：[FedAvg+GPS–SAM†.pdf](../archive/reference/SAM/thesis/Selective/FedAvg+GPS–SAM†.pdf)。
- [作者SAM代码](https://github.com/FightingFighting/GPS/tree/main/SAM)，本地commit
  `72e0c31564f46b6b6a166b54a28f2a8f48cec031`。
  核对`SAM/train.py`、`SAM/utils_/pruning.py`、`SAM/models/sam.py`、ViT-B配置和训练脚本。
- Selective候选范围和解码器训练范围采用用户确认的SAM统一协议；一般实验条件见
  [SAM公共协议](SAM_UNIFIED_LORA.md)与[Nuclei数据说明](SAM_NUCLEI.md)。

保留GPS的“逐输出神经元选择top-K输入连接、掩码只选一次并固定”机制。
选参使用官方SAM分支的分割梯度；原脚本`--times_para`默认1，对应这里的`--gps_k 1`。

| 方面 | 本项目适配 |
|---|---|
| 选参数据 | 官方SAM脚本从`val_dataset`计算梯度；这里严格只用六个可见客户端train，validation/test/U不参与 |
| 联邦选参 | 共享初始化；各客户端上传有符号梯度和与样本数；服务器计算按图像平均的全局梯度，再取绝对值选共同掩码 |
| 梯度权重 | 每个batch的mean loss梯度乘实际batch大小后累加，最后除以源端总图像数；尾批不会被过度加权 |
| 损失 | 统一BCEWithLogitsLoss(pos_weight=2)，用于选参及正式训练 |
| 模型包装 | 沿用本项目SAMSegmenter，保留各骨干预训练no_mask_embed和4→1细胞核头，不替换为参考仓库的包装器 |
| 本地优化 | Adam lr=1e-4、betas=(.9,.999)、eps=1e-8、wd=0，客户端状态跨轮保留；无warmup、调度、裁剪 |
| 参数范围 | 固定冻结Patch Embedding、块外绝对位置嵌入、Neck、Prompt Encoder及IoU预测头；D完整训练 |

以上是可复现的联邦适配，不声称复现原论文的集中式分数。
原SAM脚本使用Adam 2e-4和余弦日程；这里采用已确认的统一优化器配方。

## 参数选择与预算

候选池C为全部12个原始Transformer Blocks。GPS沿用原SAM代码的具体选择规则：

1. Q/K/V融合矩阵、注意力输出矩阵和MLP两个矩阵按**每个输出神经元的一行**选取绝对梯度最大的K个输入连接。
2. 编码器线性层bias完整训练；块内LayerNorm及相对位置参数冻结。
3. 有效Mask Decoder和任务头H全部训练，含IoU token；IoU预测头冻结。
4. 绝对值相同的连接采用较小列编号优先，固定选择位置的存储顺序。

绝对值仅在服务器合并有符号梯度之后计算，不使用客户端绝对梯度的平均或Fisher平方梯度。
不同客户端的相反梯度可以相互抵消；这对应集中式源训练目标的梯度，而非另造重要性评分。

| 默认K=1，两个ViT-B骨干相同 | 参数数 |
|---|---:|
| 编码器候选池C | 85,147,136 |
| 需要统计梯度的编码器权重 | 84,934,656 |
| 选中的编码器权重连接 | 82,944 |
| 始终训练的编码器线性bias | 82,944 |
| 有效Mask Decoder＋5参数任务头D | 3,925,733 |
| 正式训练单轮可更新参数合计 | **4,091,621，约原版SAM的4.37%** |
| 正式训练实际求梯度的候选张量规模 | 88,943,333 |

GPS采用原始top-1稀疏预算，不强制达到50%编码器更新量；不声称它与Late FT/FedSPU等参数量。
`--gps_k`可用于单独的预算辅助实验，属于不同配置，必须使用独立结果目录。
统一的是骨干、候选池、数据、优化配方和评价协议，保留方法规定的选择粒度与预算规则。

## 完整训练流程

每折开始时，以相同预训练参数及同一H初始化六个客户端的逻辑模型。
选参额外完整遍历各客户端train一次，只求梯度，不更新任何模型参数，不创建Adam状态。
客户端仅上传统计量，服务器生成一个共享掩码，再向全部源客户端下发索引。
选参过程恢复独立的数据顺序及全局随机状态，避免改变正式轮次的数据顺序。

选择完成后立即保存**第0轮last checkpoint**：包括选参完成标志、掩码、所选连接评分、
来源图像数、选择统计和通信账本。即使首轮训练中断，恢复时也不重做选参或重复累计选择成本。

正式每轮每客户端1 epoch。只上传选中权重、编码器线性bias和D，按训练图像数FedAvg。
服务器仅改写这些坐标，未选权重不参与浮点平均，从而避免对相同冻结值平均引入数值漂移。
广播后共享模型一致，P=G；按G_val保存最佳轮的同一组G/P/U/O。

## 优化器状态、通信和成本

`FixedMaskAdam`直接更新原始模型参数。固定掩码允许只存活动坐标的FP32一阶矩、二阶矩
及int64更新次数；未选坐标的状态隐含为零，参数保持不变。
这只压缩优化器状态，不新增模型参数或替换网络模块；各客户端的Adam状态仍独立、跨轮连续。

模型保持稠密前向和反向计算。结果同时记录活动坐标数、完整梯度候选规模和优化器状态字节数，
不能用4.37%的可更新参数比例推断同样比例的计算或显存。

通信分两部分，均计入到最佳轮与停止轮的总成本：

- 一次性选参：每源客户端上传84,934,656个FP32梯度和及1个int64样本数，接收82,944个int64列索引。
- 每轮训练：每源客户端上传、接收4,091,621个FP32值。固定掩码不重复传输。

索引的行号和参数名对应关系由固定模型结构确定；不上传图像或验证预测。
选择阶段的图像数、反传步数、时间、GPU峰值和上下行字节单列于`*_selection.json`、
结果JSON及汇总表的“一次性选参开销”。选参不占用200轮全局训练预算，但计算和通信不会被忽略。
主表显存包含客户端选参与训练的最大峰值；评估显存口径与其他方法一致，不计入该训练峰值。

checkpoint完整保存共享参数、固定掩码及其校验值、选中评分、选参状态、轮数、
客户端Adam及其参数名映射；框架另外保存选择指标、最佳状态、早停与CPU/CUDA随机状态。
恢复验证源客户端训练数量、候选参数形状、K、掩码校验值及压缩状态布局。

## 入口与验证

只显示GPS双骨干七折计划，共14项：

```bash
SAM_PLAN_ONLY=1 bash run_sam_benchmark.sh 5 fedavggps_sam all
SAM_PLAN_ONLY=1 bash run_medsam_benchmark.sh 7 fedavggps_sam all
```

完整Selective矩阵已接齐，共42项：

```bash
SAM_PLAN_ONLY=1 bash run_sam_benchmark.sh 5 selective all
SAM_PLAN_ONLY=1 bash run_medsam_benchmark.sh 7 selective all
```

| G | P | U |
|---|---|---|
| FedAvg+Late FT–SAM† | FedSPU–SAM† | FedAvg+GPS–SAM† |

每个入口固定一种骨干。Nuclei的unified `all`也采用这套Selective名单；
旧FedCAC/FedOMG仍可显式调用，legacy名单保持历史配置。
默认结果目录：`result/SAM/nuclei_70_10_20/sam_unified_v1/{sam,medsam}/fedavggps_sam/`。

本次仅执行实现验证，未提交正式GPS七折训练。
[专项测试](../tests/test_sam_gps.py)覆盖作者源码选参对照、有符号梯度抵消、尾批加权、
零参数更新的选参阶段、严格冻结、固定索引Adam、仅活动坐标聚合、第0轮恢复与双骨干计划。
真实GPU短流程使用六个源客户端、每集合最多4张、batch4，完成选参及两轮训练。
两个骨干测得的客户端峰值均约32.42 GiB；每客户端Adam状态为65,465,936 bytes，
分别对应4,091,621个活动坐标的两个FP32矩和int64次数。
验证记录见 [sam_gps_validation_20261023.json](audits/sam_gps_validation_20261023.json)。
