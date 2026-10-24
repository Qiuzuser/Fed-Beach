# SAM / MedSAM 统一 Selective 框架

公共协议 `sam_unified_v1`，Selective框架版本 `sam_selective_unified_v1`。
当前保留FedAvg＋Late FT–SAM†、FedSPU–SAM†、FedAvg+GPS–SAM†；
对应全局、个性化与未见客户端泛化实验角色。
SAM ViT-B和MedSAM ViT-B分别运行，相同结构、不同预训练权重和对应骨干归一化。
完整矩阵见 [SAM方法表](SAM_METHODS.md)，公共协议见 [统一实验配置](SAM_UNIFIED_LORA.md)。

| 项目 | Selective专属统一配置 |
|---|---|
| 范式 | 选择并更新原始参数；完整网络前向，不物理剪枝，不新增LoRA/Adapter/Prompt |
| 编码器候选上界C | 全12个原始Blocks，包括Q/K/V/O、MLP、块内LayerNorm、bias、相对位置参数，共85,147,136 |
| 选择规则 | 保留各方法的粒度、可选子集及固定/动态规则；仅用可见客户端训练数据选择参数 |
| 固定冻结 | Patch Embedding、块外绝对位置嵌入、Neck、Prompt Encoder和IoU预测头 |
| 共同活动集合D | 有效Mask Decoder全部原始参数＋H=Conv2d(4,1,1,bias=True)；包含IoU token，排除IoU预测头；共3,925,733 |
| 解码器处理 | 三种方法均完整训练、上传、聚合及广播D；选择算法只用于编码器 |
| 梯度通路 | 保留梯度穿过冻结模块返回活动参数；不把整个编码器/Neck包进no_grad |
| 初始化 | 原始参数加载对应骨干预训练权重；H配对初始化；同一方法所有客户端初始参数一致 |
| 本地优化 | Adam，lr=1e-4、betas=(.9,.999)、eps=1e-8、weight_decay=0；全部活动参数同学习率 |
| 生命周期 | 客户端独立、跨轮保留一/二阶矩和更新计数，不聚合优化器状态，广播后不重建状态 |
| 日程 | 无warmup、本地学习率调度或训练梯度裁剪；选择阶段额外处理按方法记录 |
| 严格冻结 | 本地未选坐标的参数、一/二阶矩和更新计数不变；活动坐标按自身实际更新次数偏差校正 |
| 恢复 | 完整全局/客户端参数、稳定参数名映射、Adam状态；方法选择掩码、评分、选择完成标记、轮次和随机状态 |
| 统计 | 实际活动参数与梯度候选规模分开；动态方法记录累计更新并集；选择计算/显存/通信成本计入总成本 |

C是共同允许的原始参数范围，不要求每种算法从C内每种参数类型采样。
GPS按原SAM发布代码冻结编码器norm/相对位置，只选择线性weight连接、完整训练线性bias。
D在三种方法中完全相同。

## 方法与实现

| 方法 | 编码器选择与聚合 | 每客户端单轮活动参数（含D） | 评估/选模 |
|---|---|---:|---|
| FedAvg＋Late FT | 默认固定后6层blocks[6:12]；训练完整Block。所有活动参数按训练图像数精确加权聚合 | 46,499,301 | P=G；G_val |
| FedSPU | 每轮重采样神经元端点；连接两端均活动才更新。按贡献客户端训练样本数逐坐标聚合；未下载坐标保留客户端历史 | 46,494,689 | P使用广播后保留历史的客户端模型；G/U服务器模型；P_val |
| FedAvg+GPS | 初始化时可见train各遍历1次，按图像数聚合有符号梯度后取绝对值；每输出神经元默认top-1连接，掩码固定；按训练图像数聚合活动参数 | 4,091,621 | P=G；G_val |

FedSPU默认目标编码器活动比例约50%，通过形状校准得到42,568,956个活动编码器参数；
神经元采样比例约0.708，而不是将50%神经元直接当成50%参数。
GPS保留原有稀疏预算：82,944个weight连接＋82,944个bias＋D。
三种方法不宣称等参数量；`lateft_last_k`、`spu_target_fraction`、`gps_k`可用于独立预算实验，配置进入断点校验。

Late FT活动集合固定，其张量内所有坐标每步同时活动，标准torch Adam的张量计数与这些坐标的更新次数一致；
前6层不进入优化器。FedSPU使用`MaskedAdam`保存逐坐标int64计数；
GPS使用`FixedMaskAdam`仅保存活动坐标的FP32矩和int64计数，未选坐标状态为隐式零。
两种稀疏实现均不依靠“将梯度置零”实现冻结，避免动量导致未选坐标继续变化。

FedSPU把下一轮的部分下载提前到本轮聚合后，并保存下一轮掩码；
P在下载完成后计算，该参数/掩码组合继续用于下一轮训练。
G评估临时补齐服务器编码器中未下发的坐标，每客户端额外下载
`4×(85,147,136−42,568,956)=170,312,720`字节；已广播的活动坐标及D不重复计费。
这次下载只用于临时全局模型，不覆盖用于P和下一轮训练的客户端历史。
GPS只聚合/广播活动连接，未选原始值不参加浮点加权，避免冻结参数数值漂移。
GPS完成选择即保存第0轮状态，恢复后不重复选参或重复计费。

## 双骨干与公共协议

两骨干均采用Nuclei七域固定7:1:2清单、零外部提示和单通道细胞核头。
SAM使用sam_vit_b_01ec64.pth及SAM mean/std；MedSAM使用medsam_vit_b.pth及逐图min-max。
非量化FP32、关闭AMP/TF32；batch4、每客户端每轮1 epoch、最多200轮。
每轮聚合/广播后验证；G/U用G_val，P用P_val；最少50轮、patience40，
min_delta=.001只控制早停计数，任何严格新高保存最佳完整状态。
G/P/U/O来自该同一checkpoint；测试数据不用于选择参数或选模。

## 入口与输出

```bash
# 两个入口各3方法×7折=21项，合计42项；仅打印正式计划
SAM_PLAN_ONLY=1 bash run_sam_benchmark.sh 0,1 selective all
SAM_PLAN_ONLY=1 bash run_medsam_benchmark.sh 2,3 selective all

# 单骨干，方法目录直接放在模型结果根目录
SAM_FLAT_OUTPUT=1 SAM_SAVE_DIR=./result/MedSAM \
  SAM_PLAN_ONLY=1 bash run_medsam_benchmark.sh 4,5,6,7 selective all
```

正式运行移除`SAM_PLAN_ONLY=1`；第二参数允许`selective`或上述三种方法标识，第三参数指定折号或`all`。
本次工作完成框架接入与验证，没有提交Selective正式七折任务。

结果和断点记录统一框架版本；汇总拒绝混合旧框架或不同骨干/预处理/数据划分。
FedCAC/FedOMG已从当前注册表、默认实验计划和结果表移除；历史代码可通过显式旧方法入口溯源，原始结果文件保留。

结构范围参考 *Parameter Efficient Fine-Tuning of Segment Anything Model for Biomedical Imaging*；
联邦与选择规则的来源及明确适配分别见 [Late FT](SAM_FedAvg_LateFT.md)、
[FedSPU](SAM_FedSPU.md)、[GPS](SAM_FedAvg_GPS.md)。
框架核查记录见 [双骨干Selective验证](audits/sam_unified_selective_validation_20261023.json)。

193项SAM回归测试全部通过，三个方法×两个真实骨干均完成两轮GPU验证，
另通过424项checkpoint、冻结坐标、Adam状态、选模和通信核查。
验证配置batch=4，每个划分只取两张图，实际批量为2；不据此报告完整batch=4峰值显存。
验证checkpoint在状态核查完成后清理，保留日志、JSON指标和审计记录；正式实验结果目录未写入这些短流程成绩。
