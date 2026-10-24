> 本文保留legacy实现与来源说明；当前双骨干v2配置、优化器和选模规则以[统一框架](VLM_UNIFIED_FULL_LORA.md)为准。

# FedAvg + PEGO-LLaVA†

实现标识为 `fedpego_vlm`。† 表示把 PEGO 的集中式视觉方法适配至 LLaVA-Med 联邦 VQA：原论文没有提出本组合，也没有验证它在 SLAKE → VQA-RAD 上的泛化结果。

## 来源与微调位置

- 论文：`/data/zlh/thesis/CLIP/PEGO.pdf`。
- 官方代码：`/data/zlh/code/CLIP/PEGO`，`JudgingH/PEGO`，commit `fb8700b4b92b0db168e1fb56b54d1631026c4f11`。
- `domainbed/algorithms/algorithms.py:PEGO.update`：正则公式、损失组合、FP32 优化步骤。
- `domainbed/networks/lora.py`：独立低秩组、初始化、直接求和的前向。
- `domainbed/optimizers.py`、`domainbed/hparams_registry.py` 和 `run.sh`：Adam、weight decay 及实际运行参数。采用 `run.sh` 覆盖后的 lr=5e-4、lambda=1e-3；不误用配置文件未覆盖的默认值。

CLIP 视觉编码器与 Mistral 全部原始权重冻结。Mistral **所有 Decoder 层**的 `q_proj/k_proj/v_proj/o_proj/gate_proj/up_proj/down_proj` 各注入独立的四组 rank=4 LoRA；`mm_projector` 的所有参数训练。embedding、norm、lm_head 不训练。LLaVA 使用的是 CLIP 视觉塔，没有另一个 CLIP 文本塔参与此模型。

每个投影使用 `W + sum_g(B_g @ A_g)`。组编号固定，各组 A 独立 Kaiming uniform 初始化，B 初始化为零，不除以组数，不另加 alpha/r 或 alpha/sqrt(r) 缩放，不使用 LoRA dropout。命令行 `alpha=r` 仅用于明确单位缩放约束。

原 PEGO 只在视觉 Q/V 上注入并正则化；本实现依用户要求扩展至 LLM Q/K/V/O 和全部三个 FFN 投影，包括 Mistral GQA 和 FFN 的矩形权重。Projector 只接受 VQA 任务损失，不参与 Preserve/Diversify。

## 正则口径与精度

令每层每个投影的 `D_g = B_g @ A_g`，`||·||_1` 表示逐元素绝对值之和：

```text
Preserve  = sum_projection sum_g     || W @ D_g.T ||_1
Diversify = sum_projection sum_(g<h) || D_g @ D_h.T ||_1
Loss      = answer_token_CE + 0.001 * (Preserve + Diversify)
```

仅在同一层、同一投影内约束不同组，每对只计一次；不跨投影、跨层或跨客户端计算正则。所有项直接求和，不按层数、矩阵大小或组数归一化。

**这里明确遵循官方可执行代码。**论文写的是 `W.T @ D_g` 与 `D_g.T @ D_h`；发布代码实际使用上述转置方向，另一个方向被注释。二者一般不等价，矩形 FFN 上的矩阵大小也不同，不能笼统称同时逐式符合论文与代码。

模型非量化，权重和模型前向使用 BF16。正则在 FP32 中计算；更新时将可训练参数及梯度暂转 FP32 执行 Adam，然后转回 BF16，Adam 一阶/二阶矩保留 FP32。这保留官方“FP32 更新后回到前向精度”的步骤；原实现前向 FP16 改为本项目要求的 BF16。冻结 7B 基座无需整体转 FP32。

计算利用 `W D.T = (W A.T) B.T` 和 `D_i D_j.T = B_i (A_i A_j.T) B_j.T` 重排，再按行分块求 L1；自定义一阶反向重算各块的符号矩阵，并对每个投影启用 checkpoint 重算。这保留数学目标与梯度，仅有浮点运算顺序差异，不用小矩阵范数近似原始正则。默认块大小256，可用 `--pego_chunk_rows` 控制中间显存。

Mistral gate/up 的输出宽度很大，正则仍需遍历输出维度平方数量的元素。分块避免同时保留大矩阵，但没有消除其计算成本，也不能保证 batch=16 在任意显卡上可运行。完整7B的耗时、显存与训练稳定性尚未实测，不能由小模型测试推断泛化提升。

## 默认超参数与联邦适配

| 项目 | 设置与来源 |
|---|---|
| groups / rank | 4 / 4；用户指定，亦为官方 OfficeHome、VLCS、TerraIncognita、DomainNet 脚本设置；PACS 原脚本为2组 |
| 正则系数 | 1e-3，同时乘 Preserve + Diversify |
| 优化器 | PyTorch Adam；非 AdamW、非 8-bit |
| lr / weight decay | 5e-4 / 0，LoRA 与 Projector 共用 |
| betas / epsilon | (0.9, 0.999) / 1e-8，官方 Adam 默认值 |
| scheduler / warmup / gradient clipping | 无；非有限损失或梯度报错 |
| optimizer 状态 | 每客户端独立、跨轮保留，不聚合；源方法连续训练向联邦的适配约定 |
| 预算 | 最多200轮、每轮1完整本地epoch、batch16；项目协议 |
| 验证与早停 | 每5轮验证；patience8、min_delta0.001、至少50轮；项目协议 |

所有客户端从同一个分组初始化开始。服务器按可见客户端**训练问答记录数** `n_i / sum_j(n_j)` 加权平均每个层/投影/组的 A 和 B，分别下发；完整 Projector 同样聚合。组编号随参数键保留，没有先求组间平均、没有先合并 BA 再分解，也没有以 `avg(BA)` 代替分别 `avg(A)` / `avg(B)`。

无私有模型参数，聚合广播后 G/P 使用同一个模型。优化器状态虽私有，不参与推理。训练与选模仅使用六个 SLAKE 客户端的训练/验证数据，保留中英文；VQA-RAD 作为固定 U，不参与选模。验证 `X=(G_val+P_val)/2` 严格新高即保存最佳；独立的 `early_stop_ref` / min_delta 仅控制早停。性能仍使用 VLM 的 normalized EM-ACC，O=(G+P+U)/3。

普通 VLM FedAvg-LoRA 默认按用户要求改为 rank16，相同投影上的低秩参数量与4×4相等，两者均训练完整 Projector。但普通 LoRA 沿用其指定 CLIP-LoRA 优化配方，PEGO 使用本页配方；两者的缩放、优化器、正则、计算量不同，参数量相等不构成只改变正则的消融实验。CLIP 方法及 FedSA 的 rank 设置未随之改变。

## 运行、记录与恢复

```bash
# 当前原生统一配方；仅打印计划。完整用法见VLM_LAUNCHERS.md
bash run_llava_med_benchmark.sh 0 fedpego_vlm all --plan_only
```

可配置 `VLM_PYTHON`、`VLM_MODEL`、`VLM_DATA_ROOT`、`VLM_SEED`，与现有 VLM 启动器一致。`all` 已包含此方法。此次实现没有启动正式实验。

默认文件前缀 `fedpego_vlm_g4_r4_seed0`：

- `.pth` / `_last.pth`：最佳及最新 checkpoint；默认每10轮保存latest，正常结束或早停时补存；每5轮及最终预算轮评估，验证新高保存best。保存全部分组 A/B、Projector、客户端 FP32 Adam 状态、RNG、配方及现有选模/效率状态。冻结基座依原 `model_name` 重新加载。
- `_loss.csv` / `_loss.png`：每轮各客户端总训练损失及均值曲线。
- `_loss_components.csv` / `_loss_components.png`：每轮每客户端任务 CE、Preserve、Diversify、加权正则、总损失；曲线在正常结束或早停时生成。客户端的各项 loss 为该轮 batch 算术均值，曲线对客户端等权平均。验证的 teacher-forcing loss 仅为 CE，与训练总目标区分。
- `_result.txt`：最佳 checkpoint 的 G/P/U/O、验证 X、最佳轮与实际停止轮、效率指标及 PEGO 配方。终端打印既有逐轮/评估记录；需要持久终端日志时可由运行环境重定向。

恢复指纹包含分组数、rank、正则系数、分块大小、优化配置和训练样本数；组数/rank变化、权重键缺失、形状不匹配、旧方法或缺失优化器状态的 checkpoint 会被拒绝。相同配置重复上述命令可恢复，改变配置应使用新目录。RNG 恢复不保证不同 GPU 并发调度时逐位一致。

通信按实际传输的每组 A/B 与 Projector 的上下行张量字节估算，累计到实际停止轮；无私有 B 的额外评估上传，也不把本地 optimizer checkpoint 写盘计作通信。冻结基座初始分发、推理通信不计入该训练通信口径。显存沿用客户端训练阶段 PyTorch peak allocated，并取各客户端最大值；不包含生成阶段。

## 验证范围

`tests/test_vlm_pego.py` 验证分组前向、rank16参数量对齐、每个投影的正则梯度、矩形投影的分块值与梯度对照、自定义反向的双精度 gradcheck、与官方正则循环的数值/梯度对照、逐组独立加权聚合、通信、FP32 Adam状态、BF16连续训练与断点恢复、参数指纹及损失记录。

`tests/test_vlm_pego_integration.py` 使用真实 LLaVA-Mistral + CLIP 小模型，CPU FP32/BF16、开启 gradient checkpointing，测试两个Decoder层全部14个目标投影、112个 A/B 参数张量及 Projector：两步训练后它们均更新，CLIP 与所有 Mistral 原始参数无梯度且完全不变。该验证不加载完整7B权重，也不替代数据集性能实验。
