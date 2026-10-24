# SAM / MedSAM 统一 Prompt 实验

公共协议为 `sam_unified_v1`，Prompt 配方版本为 `sam_prompt_unified_v1`。
本文件对应 Nuclei 七域、SAM ViT-B / MedSAM ViT-B 的统一适配；两骨干分别运行、分别汇总。
公共数据、预处理、单通道任务头、FP32、BCE 和早停设置见 [统一公共设置](SAM_UNIFIED_LORA.md)。
此处的 FedVPT 指 FedAvg+VPT，命令名称为 `fedvpt_sam`。

| 项目 | 统一配置 |
|---|---|
| 方法 | FedAvg+VPT（G）、FedPGP（P）、TRIP（U） |
| 训练范围 | 新增提示、私有因子或专家，以及5参数细胞核头H；原始骨干全部冻结 |
| 编码器 | 12层 VPT-deep，每层8×768；各层独立，同层窗口共享，上一层提示输出不传入下一层 |
| 解码器 | 输入序列末尾追加8×256，保持IoU/mask输出tokens顺序和预训练no_mask_embed |
| 初始化 | Normal(0,.02)；VPT提示与PGP sigma逐层配对，随后独立抽取PGP U/V；TRIP各专家无参数别名；H同初值 |
| 本地优化 | Adam(lr=1e-4, betas=(.9,.999), eps=1e-8, wd=0)，全部可训练参数同学习率 |
| 生命周期 | 每客户端跨轮保存Adam完整状态；不聚合状态；无warmup、调度、裁剪或Prompt dropout |
| 共享部分 | 所有方法的H共享；共享提示或专家按训练图像数精确加权上传、聚合和广播 |
| 选模 | VPT/TRIP使用G_val，PGP使用P_val；X_val为对应实际分数；同轮记录G/P/U/O |

## 方法机制

| 方法 | 参数化、训练和评估 |
|---|---|
| FedAvg+VPT | 每处一组8个直接提示；共同BCE；全部提示及H共享，广播后P=G |
| FedPGP | T_i=sigma+U_i V_i，rank4；U为8×4，V为4×d。sigma/H共享，U/V私有；P使用共享sigma+本地U/V+H，G/U仅使用sigma/H |
| FedPGP目标 | BCE_personal + CE([cos(h0,hG),cos(hG,hP)]/.5,target=0)，mu=1；特征为4个mask token输出嵌入展平；参考h0停止梯度；无额外全局分割监督 |
| TRIP专家 | 每处4专家×8token，实际加权插入8token；13个位置共用当前图像的权重；同编号专家及H聚合，P=G，无额外历史模型平均 |
| TRIP路由 | 无提示冻结编码器最后一个Block的Neck前token；容量约束聚类及Hungarian匹配固定正交键；训练/推理容量1/2，最多100次迭代，eta=tol=1e-4 |
| TRIP目标 | BCE + 无类别权重的软目标BCE，lambda=T=1；去偏项与KL(教师‖学生)梯度等价，单独记录去偏KL；不使用pos_weight=2 |
| TRIP教师 | 对应骨干的冻结、无可学习提示路径，使用H前4张mask logits；教师停止梯度。SAM和MedSAM各自执行自己的归一化一次 |

FedPGP分两次反传计算对比项对hG及hP的偏导，避免同时保留两套大计算图；
数值测试确认梯度与一次联合反传相同。TRIP路由及教师结果按图像缓存；
恢复后依据固定键和对应骨干重新计算缓存，缓存不影响训练参数或优化器状态。

| 方法 | 共享可训练参数 | 私有可训练参数 | 每客户端合计 |
|---|---:|---:|---:|
| FedAvg+VPT | 75,781 | 0 | 75,781 |
| FedPGP | 75,781 | 38,304 | 114,085 |
| TRIP | 303,109 | 0 | 303,109 |

均含5参数H，两个ViT-B骨干相同。统一位置和有效提示长度，不声称等参数预算；
TRIP固定路由键不计入可训练参数。编码器采用只计算保留图像位置query的等价实现，
提示参与key/value；与完整插入token再丢弃提示输出的结果已有数值对照。

## 恢复和记录

- 三种方法保存共享参数、全部客户端Adam状态及稳定参数名映射。
- FedPGP另外保存每个客户端U/V；广播不会覆盖私有因子。
- TRIP另外保存固定路由键、专家编号对应的参数和完整路由配置；恢复时验证配置，清除旧缓存。
- 最佳状态和last状态按公共协议保存；旧Prompt配方与当前配方的指纹不同，汇总拒绝混合版本。
- 每轮保存损失、耗时和累计通信；PGP分别记录分割、对比项，TRIP分别记录分割、去偏软BCE和KL。

## 运行

只查看计划：

```bash
SAM_PLAN_ONLY=1 bash run_sam_benchmark.sh 0,1 prompt all
SAM_PLAN_ONLY=1 bash run_medsam_benchmark.sh 2,3 prompt all
```

每条为单骨干×3方法×7折＝21个任务，合计42项；骨干由脚本名称固定。
第二参数可指定`fedvpt_sam`、`fedpgp_sam`或`trip_sam`，第三参数为折号或`all`。
正式运行时移除`SAM_PLAN_ONLY=1`。

默认结果目录为`result/SAM/nuclei_70_10_20/sam_unified_v1/{sam,medsam}/<method>/`。
本次执行的是两轮、每集合最多4张的GPU正确性检查，未提交正式七折训练。
核查记录见 [公共设置、LoRA及Prompt审核](audits/sam_framework_prompt_audit_20261022.json)。

这份配置是用户确认的统一对照适配；原方法论文/仓库依据及历史配方分别保留在
[VPT](SAM_FedVPT.md)、[FedPGP](SAM_FedPGP.md)、[TRIP](SAM_TRIP.md)文档中。
PTSAM仅作为提示适配参考，不将“编码器全12层+解码器”的完整统一配置声称为其原实验复现。
