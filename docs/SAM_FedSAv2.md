# FedSAv2：FedSA-LoRA 的 AdamW 对照

用户指定的新实验名、方法键和结果子目录均为 **FedSAv2**，输出到 `result/SAM/FedSAv2/`。这是 FedSA 的训练配方适配：只共享 A，客户端分别训练并保留 B 和输出头；训练优化直接复用现有 FedAvg+LoRA 实现。

## 训练配置

| 项目 | 配置 |
|---|---|
| 模型 | 原 SAM ViT-B，零提示，原骨干/提示编码器/IoU预测头冻结 |
| LoRA | 图像编码器与掩码解码器 q/v，r=16，alpha=16，dropout=0 |
| 本地可训练参数 | A、B、两类输出头，共684,042个（0.73%） |
| 优化器 | AdamW，lr=5e-4，betas=(0.9,0.999)，eps=1e-8 |
| 衰减 | weight_decay=0.1，bias=0；与现有 FedAvg+LoRA 分组一致 |
| 调度 | 按客户端累计步数，6%线性warmup后线性衰减；200轮上限对应约前12轮warmup |
| 裁剪 | 全部可训练参数的全局梯度范数上限1.0 |
| 优化器生命周期 | 每客户端每轮重新建立，与 FedAvg+LoRA 一致 |
| 本地训练 | 每轮1 epoch，batch4，Dice+BCE |
| 精度 | 非量化FP32，关闭AMP/BF16/TF32 |
| 主选模/早停 | validation X=(G_val+P_val)/2，eval5、patience8、minimum50，最多200轮 |

`FedSAv2SAM.make_optimizer` 与 `before_step` 直接调用 `FedAvgLoRASAM` 的对应实现，避免 AdamW、调度或裁剪出现两套不同逻辑。SGD版 `fedsalora_sam` 的实现与既有输出保持独立。这里同时改变优化器、lr、wd、dropout、调度及裁剪，是整套训练配方对照，不是纯优化器消融，也不声称已经调出最优配置。

## 私有状态与评估

每轮只按可见训练样本数聚合/广播 A；B和输出头留在 `private_states[client]`。P始终加载全局A + 自己的B + 自己的头。全局评估所用的平均张量仅加载到工作模型，不写回全局A状态或各客户端私有状态；保存checkpoint使用这些原始状态，因此平均值不成为客户端训练状态。

`--fedsa_global_head` 明确记录 G/U 的完整模型定义，并进入实验指纹：

- `mean`：与v1相同，临时平均可见客户端的 B 和头。G/U共享这一个模型；P仍使用私有B/头。
- `val_select`：只临时平均B；对每个可见客户端头，在所有可见validation上计算宏平均Dice，选最高者（平局取最小客户端编号），作为本次G/U共同使用的唯一头。头本身不平均，不使用test/U选择；选中客户端编号写入checkpoint以复现G/U，私有参数不被覆盖。每次正常评估重新选择，候选分数记录在 `evaluation_preparation`。

用户已明确选择 **val_select**，作为本次FedSAv2正式实验的默认值和启动器固定配置：只平均B，G/U共用可见validation选出的一个私有头，头不平均。`mean`仅保留为显式CLI对照选项，不用于本次队列。两种定义的G/U与X不能当作相同口径；单独头选择是本次确认的适配规则，不是FedSA原论文规定的全局头。

每轮训练通信仍只含A；每次正式评估为构造G/U收集一次B和输出头，沿用v1的通信计数。`val_select` 的额外候选验证属于集中评估开销，不计入客户端训练显存；候选头验证无需额外训练。

## 两种最佳模型

主checkpoint `FedSAv2_unseen{k}_seed0.pth` 按严格最高X保存，所有主表G/P/U/O取该轮测试值。min_delta=.001只用于早停计数，不阻止微小新高保存。

另存 `FedSAv2_unseen{k}_seed0_bestP.pth`，按严格最高P_val保存，含该轮完整指标和各客户端私有状态。结果JSON的 `personal_best_diagnostic` 单独记录这一辅助结果；主表不会使用它替换官方X选模结果。最新断点 `_last.pth` 包含两份最佳状态，续训会恢复两种最佳文件、私有参数、通信计数及随机状态。

## 启动及验证

```bash
SAM_PYTHON=/public/xingyuezhao/miniconda3/envs/fedfms/bin/python \
  bash run_sam_benchmark.sh 0,1,2,3 FedSAv2 all
```

这是独立命名的重跑，使用启动器的显式 `FedSAv2` 方法参数；基础 `all` 清单仍为既有方法。排队时使用已有统一调度器，四折只允许GPU0/1/2/3。

测试 `tests/test_sam_fedsav2.py` 覆盖独立AdamW/调度/裁剪参照、每轮新优化器、仅A聚合、G/P切换不污染私有B/头、全局头选择仅访问可见validation、X/P两种最佳独立保存、50轮下限及崩溃续训。启动器测试验证精确命名、输出目录、四折GPU分配和头定义参数。

2026-10-16 全部SAM回归与启动器检查为 **114 passed，37 subtests passed**。GPU3加载真实SAM/Fundus，以batch4、每划分前8张完成两轮 `val_select` 方案验证，训练峰值约 **29.22 GiB**；全局A/私有B及头均为有限FP32，两份最佳checkpoint、仅validation选头、通信量与G/P/U/O运算检查通过。此验证不作为正式四折成绩。记录见 `result/SAM/FedSAv2/logs/`。确定默认值后另核验FedSAv2和启动器；正式四折提交记录见 `queue_submission.json`。
