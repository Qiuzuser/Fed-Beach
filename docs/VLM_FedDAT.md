# FedDAT-LLaVA†：实现、官方配置与适配说明

`feddat_vlm` 已修正为顺序交替更新的 Dual-Adapter Teacher。冻结 CLIP Vision Encoder 和 Mistral 的全部原始参数；每个 Mistral FFN 输出后插入共享 `As`、私有 `Ac` 和冻结的轮初副本 `Âs`，完整训练 `mm_projector`。这是从 ViLT/ALBEF 迁移到生成式 LLaVA-Med 的实现，论文表格应保留 `†`。

参考论文：Chen et al., *FedDAT: An Approach for Foundation Model Finetuning in Multi-Modal Heterogeneous Federated Learning*, AAAI 2024。本地文件为 `/data/zlh/thesis/VLM/FedDAT-LLaVA.pdf`。代码依据为 [HaokunChen245/FedDAT](https://github.com/HaokunChen245/FedDAT/tree/8ed970aa0903276f09735d38b14cabc1c57db6e7)，commit `8ed970aa0903276f09735d38b14cabc1c57db6e7`；本地 `/data/zlh/code/VLM/FedDAT`。参考图为 `/data/zlh/reference/1.png`、`2.png`。

## 模型与通信

每个 Adapter 是有 bias 的 `Linear(d,r) → ReLU → Linear(r,d)`，两个权重均以 `Normal(0,0.02)` 初始化，bias 为零。采用官方 `adapter_reduction_factor=16`，因此 Mistral-7B 的 `r=4096/16=256`。`As`、`Ac` 独立初始化；`Âs` 从 `As` 复制且不训练。Mistral 原有 block residual 保留，Adapter 作用于 FFN 输出 `h`：

```text
共享分支：h + As(h)
DAT 分支：h + 0.5 Âs(h) + 0.5 Ac(h)
```

官方位置对应 `adapter_1=As`、`adapter_0=Ac`、`adapter_2=Âs`。原实现中的 GELU、上投影零初始化、宽度64，以及 P 分支 `h+As+Ac` 均已替换。

只聚合并广播 `As + mm_projector`；`Ac` 和 `Âs` 保留在对应客户端。官方 `src/train/main.py` 实际传入 `nums=[1,...,1]`，本项目据此采用可见客户端**等权平均**，不将 helper 支持的样本加权误当作官方实际配置。服务器状态不保存私有参数。

每个客户端本地轮开始时，在载入服务器共享参数后复制 `As → Âs`。随后整个本地轮、聚合广播及该轮评估期间保持这个副本不变；下一轮本地训练开始才刷新。评估和加载权重不会隐式覆盖 `Âs`。

## 训练目标与顺序

使用三次前向和两次独立的 `backward → optimizer.step → scheduler.step → zero_grad`，对齐 `task_trainer.py::train_step` 的执行顺序：

1. DAT 无梯度前向，获得本 batch 的教师分布。
2. 共享分支前向，以 `(CE + α KD) / 2` 更新 `As + Projector`，`Ac` 不更新。
3. DAT 重新前向，以 `(CE + β KD) / 2` 更新 `Ac + Projector`，`As` 不更新。此处教师是第2步**参数更新之前缓存的共享预测**，不是再次计算的新预测。

`Âs` 始终冻结。Projector 在两阶段均训练，因此第3步重新构造多模态 embedding 和计算图，不能复用第2步的旧图。切换分支前先完成 backward，以保证激活检查点重算时的分支和梯度开关一致。CLIP 和冻结 Mistral 子层保持 eval；仅开启 Mistral 的 checkpoint 调度及可训练 Projector 的训练模式，梯度仍经过冻结语言模型传回 Adapter/Projector。

`CE` 是回答 token 的因果交叉熵。KD 使用相同回答位置的词表分布：`logits[t-1]` 对应 `labels[t]`；图像、问题、系统提示和 padding 的标签为 `-100`，不作为蒸馏目标。实现只对选中的回答预测 hidden states 投影到完整词表，避免为全部图像/问题 token 保存词表 logits。

**论文/参考图与发布代码的 KL 方向不同。** 当前遵循论文式(5)及参考图，明确使用：

```text
KD(student, teacher) = T² KL(softmax(student/T) || stopgrad(softmax(teacher/T)))
T = 3；α = β = 1
```

官方 `task_trainer.py::kl_loss(output, target)` 的 `F.kl_div(log_softmax(output/T), softmax(target/T))` 实际计算 `KL(teacher || student)`。本实现不能声称与这个发布函数逐项相同。保留源码的温度3、`T²`、整个损失除以2和恒定系数1；论文叙述的 α/β 指数增长未出现在实际训练分支中，因此没有额外实现。原工程的 `CE + 0.5 KL` 不等于源码的 `(CE+KL)/2`。

## 优化器和默认参数

| 项目 | 当前设置 | 官方依据或适配 |
|---|---|---|
| 优化器 | PyTorch AdamW | `task_trainer.py::create_optimizer` |
| 初始 lr | `1e-4` | `src/train_albef.sh` |
| betas | `(0.9,0.98)` | 官方 AdamW 参数 |
| epsilon | `1e-8` | `task_configs_fed.py` |
| weight decay | `0.01` | 同上；bias 和 `LayerNorm.weight` 不衰减 |
| Adapter reduction | `16`，Mistral-7B 宽度256 | `modeling/models/adapter.py` |
| KD 温度、系数 | `T=3`、`α=β=1` | 源码默认值；KL方向采用论文，见上文 |
| 优化器生命周期 | 每客户端每通信轮重新创建，轮内共用 | `TaskTrainer.train` |
| 调度 | 10% linear warmup，polynomial power1，lr_end0 | 同上，每 batch 前进两步 |
| 调度总步数 | `len(client_loader) × 15` | `CrossVQATrainer` 的 `num_epochs`；CLI默认15 |
| 梯度裁剪 | 无；非有限梯度直接报错 | 未额外引入裁剪阈值 |
| 通信轮数 / local epoch / batch | `200 / 1 / 16` | 项目统一协议；官方示例 batch2 |
| 精度 | 非量化 BF16；FP32 CE/KD、AdamW moments及更新 | 项目协议；原官方 accelerate 配置使用 FP16 |
| 验证 / 早停 | 每5轮；patience8，最少50轮 | 项目统一协议 |

**调度的15不是本地训练15遍。** 发布程序每次 `train()` 重建 scheduler，horizon 为 `15N`，但实际 local epoch 只遍历 `N` 个 batch，每 batch 调度两次，故该轮只前进 `2N` 步。保留这一实际代码行为，没有擅自改成每轮 `2N` 步衰减到零，也没有改成跨200轮的全局调度。warmup 长度取 `int(0.1 × 15N)`，第一个更新使用 LR0。可通过 `--dat_schedule_epochs` 明确修改实验配置。

模型权重存储和前向使用 BF16，更新前临时将训练参数/梯度转 FP32，AdamW moments 保留 FP32，更新后权重转回 BF16；不使用8-bit优化器。这里没有保留额外的长期 FP32 master 权重副本，BF16舍入仍是精度协议的一部分。复现成本需包括三次前向、两次反向，不能按单次 CE Adapter 的时间推算。

## G / P / U 和 checkpoint

| 指标 | 使用的参数 |
|---|---|
| G | 聚合后的 `As + Projector`，不访问任何客户端私有状态 |
| P | 广播后的 Projector + 该客户端保留的轮初 `Âs` 与训练后的 `Ac`，按 DAT 的0.5/0.5组合 |
| U | 与 G 相同的共享分支，在固定 VQA-RAD 上直接推理 |

官方主要部署/汇报分支只用 `As`；P 使用其 DAT 诊断分支，是为本项目 G/P/U 协议做的明确扩展。广播后的新 `As` 已存入客户端，但 DAT 的私有教师副本仍是轮初版本，不能在评估时偷偷换成新 `As`。两种模式的评估 loss 都是各自的回答 CE；生成也使用同一分支。

保持 `X=(G_val+P_val)/2` 严格最大值保存最佳模型，`min_delta` 仅控制早停。最佳/最新 checkpoint 都保存服务器共享状态、每客户端的 `As/Ac/Projector`、每客户端 `Âs`，以及优化器/调度、轮次、RNG、通信统计和完整 FedDAT recipe。优化器状态用于审计；开始下一本地轮仍按官方规则重建。单机联邦模拟的磁盘 checkpoint 包含客户端私有状态，不表示这些参数作为联邦上传载荷传给服务器。

旧实现 checkpoint 缺少冻结教师快照，结构和训练规则也不同，不能继续恢复为新协议；校验会拒绝旧 recipe。其他方法的无关默认值保持原值，避免因 FedDAT 修复使其 checkpoint 指纹改变。

## 参数量与产物

对32层、隐藏维4096、宽度256，每支 Adapter 总计 `67,248,128` 个参数；共享和私有两支共 `134,496,256`。若使用默认 `1024→4096→4096`、含bias的 Projector，则增加 `20,979,712`，总可训练参数为 **155.476M**。冻结 `Âs` 另有67.248M，影响驻留显存但不计入可训练参数或通信量。

上述结构的共享载荷 `As+Projector` 为88,227,840个参数，BF16单向176,455,680 bytes；每客户端每完整轮上传＋下载为352,911,360 bytes。实际日志按张量 dtype/shape 计算，并按实际停止轮数累计。此估算不含基座初始分发、传输封装、标量指标和单机集中评估的模型搬运。Memory 为训练阶段 PyTorch peak allocated，包含模型/激活/梯度/优化器及冻结副本，不包含生成阶段或 allocator reserved，更不是 `nvidia-smi` 总占用。

统一入口：

```bash
bash run_vlm_benchmark.sh 0 feddat_vlm
```

直接入口 `python main_vlm.py --alg feddat_vlm` 使用相同算法默认值。默认文件前缀为 `feddat_vlm_rf16_seed0`，位于 `VLM_SAVE_DIR` / `--save_path`。保存最佳权重、每10轮及正常结束/早停时的最新权重、每轮loss CSV/曲线、能力与效率指标，以及 `*_loss_components.csv` 中的两个 CE、两个 KD、两个阶段损失、总损失和轮末LR。完整 recipe 写入启动日志、结果文本和 checkpoint。`--adapter_size` 可显式覆盖宽度，但属于偏离默认 reduction16 的实验配置。

本轮验证包括 Adapter 对照官方代码、KL数值和梯度、三前向/两更新顺序、聚合与私有隔离、官方学习率曲线、冻结副本恢复和精确续训，以及 CPU 上真实小型 CLIP+Mistral 的 FP32/BF16 因果对齐、梯度检查点一致性和两种分支的缓存生成。未启动完整7B正式实验，未测量其实际峰值显存、耗时或性能。
