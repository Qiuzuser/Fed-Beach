# FedAvg＋Late FT–SAM†

> 当前双骨干统一范围、优化器与方法矩阵见 [Selective统一框架](SAM_UNIFIED_SELECTIVE.md)。

方法标识：`fedavglateft_sam`，结果目录：`result/SAM/fedavglateft_sam/`。
请求开头的“VLM”按其后SAM结构、OD/OC任务头和SAM参考路径解释为SAM实验。

## 来源与训练配方

- 用户提供的`archive/reference/SAM/thesis/Selective/FedAvg＋Late FT–SAM†.pdf`实际是
  McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data*，
  AISTATS 2017，聚合遵循可见训练样本数权重。
- Late FT结构参考 *Parameter Efficient Fine-Tuning of Segment Anything Model for Biomedical
  Imaging*，MIDL 2025，[论文](https://arxiv.org/abs/2502.00418)，
  [代码](https://github.com/computational-cell-analytics/peft-sam)。
- 训练配方按用户指定的`archive/reference/SAM/code/Selective/FedFMS`，
  commit `ad32ae2ca34bb478969737bc7fe27984307212bd`，
  `train_fed_sam_ft.py`与`run_ft/run_fed_sam_fundus_ft.sh`。

| 项目 | 配置 |
|---|---|
| 优化器 | Adam，lr=1e-4，betas=(0.9,0.999)，eps=1e-8，weight_decay=0 |
| 调度／梯度裁剪 | 无；源码clip_value参数没有用于梯度裁剪 |
| 优化器生命周期 | 每客户端独立，Adam step和一二阶矩跨轮保留，非活动状态放CPU |
| 损失 | BCEWithLogitsLoss，pos_weight=2，按B/C/H/W均值；不额外添加Dice loss |
| 训练量 | 每可见客户端每轮1 epoch，最多200轮，batch4 |
| 精度 | 原始非量化SAM、FP32，无AMP/BF16，关闭TF32 |
| 聚合 | 精确的可见训练样本数权重n_i/Σn_j，聚合并广播全部可训练参数 |

参考代码按数据量聚合后将权重舍入到两位小数、最后一项补差；本实现按FedAvg论文和统一
划分使用精确比例。源Fundus启动脚本batch6、默认100轮、seed1337，按benchmark改为
batch4、最多200轮、seed0。这里采用FedFMS配方，和已有Full-FT基线的MedSAM
AdamW/Dice+BCE配方不同；没有声称这些参数已在本任务搜索至最优。

## 训练范围

| 部位 | 行为 |
|---|---|
| 编码器blocks[0:6] | 冻结 |
| 编码器blocks[6:12] | 训练整个原始Block，包括Attention、MLP、块内LayerNorm、bias和相对位置参数 |
| Mask Decoder＋OD/OC输出头 | 训练参与分割损失的参数 |
| Prompt Encoder、Patch Embedding、块外位置嵌入、Neck | 冻结 |
| IoU prediction head | 不参与分割损失，冻结；IoU token仍可通过注意力参与分割训练 |

不新增Adapter/LoRA/Prompt参数，不改变SAM前向结构和参数名。普通图像输入下冻结前缀
自然不建立梯度图；**冻结Neck必须保持可微前向**，使梯度传回后6块，不能把整个编码器或
Neck包在no_grad中。

全部阶段使用points=None、boxes=None、masks=None；保留预训练no_mask_embed，按batch
扩展提示嵌入。输入1024×1024，输出256×256的OD/OC独立二元logits。可训练参数
46,499,306，原始SAM分母93,735,472，即46.50M/49.61%。正式启动器固定K=6；
`--lateft_last_k`仅用于显式消融，并进入指纹与checkpoint范围校验。

MIDL原研究更新Prompt Encoder且包含交互提示；这里冻结和零提示为用户指定适配。
FedFMS发布代码中的point构造路径未移入本benchmark，†表示这些适配。

## G/P/U、选模及续训

- G：全局模型在可见test上的客户端宏平均Dice。
- P：聚合广播后的客户端模型，无私有推理参数，P=G；Adam状态只影响后续训练。
- U：同一个全局模型在留出客户端全部图像上评价；留出域不参与训练或选择。
- O=(G+P+U)/3；X=(G_val+P_val)/2=G_val。

每5轮及最后轮评估；patience8次评估、至少50轮。X任何严格新高都保存最佳权重及同轮
测试值，min_delta=.001仅控制patience重置。每10轮及停止轮保存续训状态，包含全局参数、
每客户端Adam、最佳快照和随机状态。K、正类权重进入配置指纹，checkpoint另存训练参数名
和scope版本，拒绝不同训练范围或非可见客户端优化器状态。

每轮三个客户端FP32上传＋下载为`46,499,306×4×2×3=1,115,983,344 bytes`，约1.039 GiB。
冻结参数不重复传输，Adam状态本地保留。训练显存由SAMEfficiencyTracker按客户端记录；
每轮另记BCE、实际优化步数和lr。

## 运行与产物

```bash
SAM_PYTHON=/public/xingyuezhao/miniconda3/envs/fedfms/bin/python \
  bash run_sam_benchmark.sh 4,5,6,7 fedavglateft_sam all
```

正式四折通过现有统一调度器排队，允许GPU仅4/5/6/7，保留先前任务顺序。实际提交见
`result/SAM/fedavglateft_sam/queue_submission.json`；命令见`launch_plan.jsonl`；
源代码与参考文件哈希见`implementation_manifest.json`。

各折输出`fedavglateft_sam_unseen{k}_seed0_result.json/.txt`，最佳`.pth`，续训`_last.pth`，
逐轮训练`_rounds.jsonl`及评估`_evals.jsonl`。汇总名称为`FedAvg＋Late FT–SAM†`。

## 验证范围

`tests/test_sam_lateft.py`覆盖真实SAM模块零提示、完整块范围、梯度穿过冻结Neck、冻结
参数逐位不变、ViT-B完整参数预算、独立Adam多轮数值对照、加权聚合、P=G、通信量、
严格最佳X保存、50轮下限及中断恢复。验证日志保存在结果目录`logs/`。

全部GPU已有任务时，真实checkpoint、1024输入、FP32/batch4的功能验证在CPU执行；
它与正式四折结果隔离，不提供正式分割精度或GPU峰值结论。检查结果写入
`logs/real_cpu_validation.json`。其他SAM方法的CPU回归也一并检查。
