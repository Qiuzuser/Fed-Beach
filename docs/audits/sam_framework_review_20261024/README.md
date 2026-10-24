# SAM / MedSAM 框架复核（2026-10-24）

依据本轮用户给定的公共设置及LoRA、Prompt、Adapter、Selective框架，检查
`main_sam.py`、两个shell入口、13个当前方法、模型注入、数据加载、选模恢复和效率统计。
核对对象是当前Nuclei unified实验；legacy只保留历史复现。

## 结果与修正

训练及评估语义符合给定配置。修正了三项逻辑通信漏计：

- FedSA：每客户端上传私有B/H后，额外下载平均B和其他客户端的候选H，以便在本地validation上选头；
  本地H直接复用，选定H用于G/U，不改写私有状态。默认六个可见客户端，每客户端新增下载1,327,204字节/次。
- FedSPU：P使用部分广播后的本地历史；G临时下载尚未广播的全局编码器坐标。
  默认每客户端新增下载170,312,720字节/次；不向客户端私有历史回写这些临时值。
- FedDG-GA：两个用于调整权重的FP64验证反馈分数，每客户端每轮增加16字节上传。

新统计版本`sam_distributed_evaluation_comm_v2`进入实验指纹。已在训练广播中传送的参数不重复计费；
普通报告分数、初始骨干部署和checkpoint I/O不计入。这是串行模拟器对应的逻辑载荷，不是实测网卡字节。
历史结果不回写，新旧统计口径不能混合汇总。

同时补充：所有当前unified方法拒绝超过200轮的通信预算；模型/算法/数据/训练实现的源码SHA256
写入结果和断点身份；不同实现不能混合汇总。七折未齐的均值标记为阶段统计。
`SAM_SAVE_DIR`中已有不兼容身份时拒绝覆盖；原实验可用原固定代码快照继续，新版本另设输出目录。

## 逐项核对

| 项目 | 结论 |
|---|---|
| 数据 | 887张、七域；623/89/175固定清单；七折各有六个可见域，U包含对应域全部图像 |
| 划分依据 | PanNuke四域为图像级；MoNuSAC2020/TNBC/MoNuSeg保留已知患者或切片组；不将PanNuke宣称为患者独立 |
| 输入 | 预生成1024×1024 RGB与256×256单通道二值标签；无在线增强；加载器仅做一次/255 |
| 归一化 | SAM为mean/std，MedSAM为逐图整体min-max；模型执行一次，常量图像处理通过回归 |
| 外部提示 | points/boxes/masks均None；保留no_mask_embed、位置编码及原输出tokens |
| 公共冻结/任务头 | 原Prompt Encoder与IoU预测头冻结；H为Conv2d(4,1,1,bias=True)，5参数；Selective保留可训练IoU token |
| 精度 | 真实权重和全部可训练参数FP32；无量化/AMP；主循环关闭TF32；优化器矩FP32 |
| 基础损失与指标 | BCEWithLogitsLoss(pos_weight=2,mean)；logit>0；逐图Dice、双空1、单空0；蒸馏不套pos_weight |
| 联邦与评价 | 普通FedAvg使用真实训练图像数；GA、FedSA、FedPGP、FedSPU、Ditto保留各自共享/私有规则；P在聚合广播后评价 |
| 选模与早停 | G/U选G_val，P选P_val；test/U不选轮；严格新高保存、平局较早轮；stop_ref+.001、最低50、patience40、最高200 |
| 保存恢复 | 每10轮及结束保存last；best包含方法状态、优化器、早停、随机状态；断点恢复与不中断训练对比通过 |
| 本地预算 | 默认batch4、保留尾批、每轮1 epoch；Ditto两个分支各1 epoch，成本单列；GPS另有一次训练集选参过程 |
| LoRA | 12编码器块及7处解码器注意力的Q/V，共38处；独立A/B，K冻结；16或4×4，scale1；PEGO正则系数1e-3 |
| Prompt | 12×8×768编码器深层提示及8×256解码器提示；FedPGP rank4私有U/V；TRIP四专家合成8个有效token、固定路由键与匹配骨干教师 |
| Adapter | 编码器24＋解码器6个，Linear-GELU-Linear含bias；MLP并行scale.5；Ditto私有正则中心为轮初全局参数 |
| Selective | 候选C=85,147,136，始终活动D=3,925,733；保留完整前向；GPS/FedSPU未选坐标、矩及计数不更新，按活动次数校正Adam |
| 优化器 | 四类PEFT均持久客户端Adam，lr1e-4、betas(.9,.999)、eps1e-8、wd0，无warmup/日程/裁剪；Ditto按分支独立 |
| 全参基线 | 用户未另给其优化器配置，保留已记录的AdamW(lr1e-4,wd.01)、每轮重建；使用当前公共BCE，不声称采用PEFT持久Adam |
| Memory | 保留实际客户端训练/选参阶段allocated峰值口径；不含评估阶段，不是reserved或整卡占用；本次CPU检查不提供新的GPU显存数字 |

用户总述中的LoRA“V投影”与详细框架“Q/V、38处、684,037参数”不一致。
当前实现及本次核验均按详细框架的Q/V执行。

## 双骨干实际参数预算

使用两份真实预训练权重，各13种方法，全部完成原生1024输入、256输出的CPU FP32前向。
所有输出有限、形状为`[1,1,256,256]`。初始化无增量的LoRA及Selective与同骨干原模型输出逐位一致。

| 方法 | 每客户端训练/活动参数 |
|---|---:|
| 全参数FedAvg | 93,596,645 |
| FedAvg-LoRA / FedSA-LoRA / PEGO | 684,037 |
| FedVPT | 75,781 |
| FedPGP | 114,085 |
| TRIP | 303,109 |
| FedAvg-Adapter / FedDG-GA-Adapter | 7,299,461 |
| Ditto-Adapter | 14,598,922；单分支/单次推理7,299,461 |
| Late FT（后6块） | 46,499,301 |
| FedSPU（约50%编码器活动标量） | 46,494,689 |
| GPS（每输出神经元top-1） | 4,091,621 |

SAM和MedSAM参考参数分母均为93,735,472。各方法、两骨干的H初值一致；
普通LoRA/FedSA的A与PEGO按组拼接的A一致；FedVPT/FedPGP共享提示一致；三Adapter方法初值一致。
逐项结构/参数、权重SHA256及配方分别保存在`architecture_sam.json`和`architecture_medsam.json`，
初始化校验在`initialization.json`，源码及环境身份见`environment.json`。

预处理参考核验了本地FedFMS的PanNuke、MoNuSAC、TNBC、MoNuSeg脚本，均为图像INTER_LINEAR、
标签INTER_NEAREST。本次直接复用固定预生成数组，没有从原图重新生成数据；参考代码校验值保存在环境记录中。

## 验证范围

- 7个真实数据折，12个PEFT方法及全参基线×2个真实骨干，共26次完整结构前向。
- 两个入口共182项计划，逐项验证方法/骨干/折号、batch4、200轮、每轮验证、50/40/.001和选模方向。
- 原SAM回归178项通过；修改后相关70项中69项直接通过，1项仍预期旧表格文字，更新为“阶段统计”后通过。
- 最后复测该汇总项及旧FedSA/FedSAv2兼容用例，共12项通过。跨轮优化器、私有状态、严格冻结和恢复测试均通过。
- 去重后覆盖193个测试项（178个原SAM项、6个新增协议/通信项、9个Nuclei项）。详见`verification.json`及日志。

本次未提交正式七折训练，也未改写既有实验结果或检查点。26次前向的batch为1，不能当作正式batch4的显存/性能结果。
