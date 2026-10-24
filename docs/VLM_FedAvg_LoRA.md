> 本文保留legacy实现与来源说明；当前双骨干v2配置、优化器和选模规则以[统一框架](VLM_UNIFIED_FULL_LORA.md)为准。

# VLM FedAvg + LoRA：微调范围与官方配方迁移

`fedavglora_vlm` 冻结 LLaVA-Med 的 CLIP 视觉编码器，在 Mistral-7B **每个 Decoder 层**的 `q_proj/k_proj/v_proj/o_proj/gate_proj/up_proj/down_proj` 上分别训练 LoRA A/B，并全参数训练 `mm_projector`。Mistral 原始权重、embedding、norm、lm_head 均冻结。LLaVA 只使用 CLIP 视觉塔，没有另一个 CLIP 文本编码器参与训练。

此处按用户指定的 CLIP-LoRA 源码迁移 LoRA 及优化配置，结合 FedAvg；不是声称 CLIP-LoRA 原文提出了 VLM 联邦算法，也不是 LLaVA-1.5 的官方 LoRA 训练配方。后者公开脚本使用 r=128、alpha=256、不同的 Projector 学习率等设置，与本次指定参考不同。

## 来源及默认配置

- FedAvg 论文：`/data/zlh/thesis/CLIP/FedAvg.pdf`，Algorithm 1 按客户端训练样本数聚合；论文原算法采用 SGD，此处结合指定 LoRA 方法的 AdamW。
- CLIP-LoRA 论文：`/data/zlh/thesis/CLIP/CLIP-LoRA.pdf`。
- 指定源码：`/data/zlh/code/CLIP/CLIP-LoRA`，commit `ce3701ba370576f082e1295fbd90760961ead724`。
- `run_utils.py:get_arguments` 给出 rank、alpha、dropout 和 lr；`lora.py:run_lora` 给出 AdamW 和逐更新余弦退火；`loralib/layers.py:LoRALayer/LinearLoRA` 给出缩放、初始化和 dropout 位置。

| 项目 | 本项目默认值 |
|---|---|
| LoRA rank / alpha | 16 / 1；rank 按用户要求设置，指定 CLIP-LoRA 仓库默认 rank=2 |
| 缩放 | alpha / sqrt(r)，与指定源码一致 |
| LoRA dropout | 0.25，仅作用于低秩分支的输入 |
| 初始化 | A：Kaiming uniform；B：零 |
| 优化器 | 普通 PyTorch AdamW，无 8-bit 状态压缩 |
| 学习率 | 2e-4，LoRA 与 Projector 相同 |
| betas / epsilon | (0.9, 0.999) / 1e-8 |
| weight decay | 0.01，应用于全部可训练参数 |
| 调度 | 每次 optimizer.step 后 CosineAnnealingLR，eta_min=1e-6，无 warmup |
| 梯度裁剪 | 不裁剪，与指定源码一致；非有限 loss/梯度直接报错 |
| 精度 | 非量化 BF16 权重；不使用 FP16 GradScaler |
| 实验预算 | 最多 200 轮，每轮 1 本地 epoch，batch=16 |

原 CLIP-LoRA 使用分类交叉熵、batch=32 和 `500 × shots` 更新。本项目根据 VLM 任务保留回答 token 的因果交叉熵，替换注入范围、训练预算和精度；Projector 的全训练及同学习率是这次迁移设置。它们不能描述为 CLIP-LoRA 原实验的逐项复现。

当前 VLM 普通 LoRA 默认 rank 从 2 调整为用户指定的 16，用作 [PEGO-LLaVA 的 N=4、r=4](VLM_FedAvg_PEGO.md) 参数量对照；仍使用指定 CLIP-LoRA 的 alpha、dropout、AdamW 和余弦调度。两者相同位置的低秩参数数目相等，但优化器、缩放、目标和计算量不同，不能将全部性能差异归因于正则化。此处不改变 CLIP 实验的 rank 或 FedSA-LoRA 的官方 rank=8。已有 r=2 实验需显式传入原配置才能恢复；不能加载到 r=16 模型中。

## 联邦更新和断点

仅使用六个可见 SLAKE 客户端的**训练问答记录数**作为 n_i：A、B、Projector 的每个参数张量分别按 `n_i / sum(n_j)` 聚合，下发覆盖所有客户端。不是平均 `B @ A`；`avg(B) @ avg(A)` 一般不等于 `avg(B @ A)`。VQA-RAD 不参与聚合、调参或选模。

优化器状态在同一客户端跨轮保留，不聚合；同一 GPU 切换客户端时，连首次训练的空状态也必须加载，防止继承前一客户端的动量。每个客户端独立维护余弦调度，周期为 `200 × len(该客户端训练 DataLoader)` 个优化步骤。不同客户端数据量不同时周期长度不同，但完成轮数相同时相对进度相同。该优化器跨轮语义是从集中式连续训练迁移而来的明确约定。

checkpoint 保存 A/B、Projector、各客户端 Adam 状态、调度状态，以及 Torch CPU/CUDA、NumPy、Python RNG 状态。恢复校验配方指纹、训练样本数、总轮数和调度进度；旧等权聚合、r=8/alpha=16、无调度或缺少优化器状态的 checkpoint 不兼容。请使用新输出目录，保留旧实验记录。RNG 状态恢复不保证不同 GPU 并发调度下逐位复现。

模型加载严格检查全部可训练参数的键和形状，注入时检查每层七个目标均存在。评估不把 LoRA 合并进 BF16 基座，避免重复合并/解除合并带来的舍入漂移。

无私有模型参数，广播后 G/P 使用相同模型。验证 X=(G_val+P_val)/2 严格新高选模，min_delta 只控制早停；默认每5轮验证，每10轮保存latest，正常结束或早停时补存，验证新高即时保存最佳权重。性能指标为 normalized EM-ACC，U 为固定 VQA-RAD，保留 SLAKE 中英文数据。200/1/16、patience=8、至少50轮的协议不变。

参数配方写入 checkpoint、结果文本和恢复指纹。通信仅包含上传/下发的 A/B 与 Projector，按实际张量精度估算；本地优化器 checkpoint 写盘不计作网络通信。冻结基础模型仍须通过同一 `model_name` 加载。

## 使用与验证

```bash
# 当前原生统一配方；仅打印计划。完整用法见VLM_LAUNCHERS.md
bash run_llava_med_benchmark.sh 0 fedavglora_vlm all --plan_only
```

测试覆盖官方 LinearLoRA 输出/梯度对照、七类投影冻结范围、样本加权聚合、同 GPU 客户端状态隔离、完整余弦周期、断点前后更新一致性和不完整 checkpoint 拒绝。

真实 LLaVA-Mistral + CLIP 小模型另在 CPU FP32/BF16 上测试，开启 gradient checkpointing，两步训练验证所有层 A/B 与 Projector 有梯度并更新，CLIP 和所有原始 Mistral 参数无梯度且完全不变。这验证实现与梯度路径，不代表已完成 Mistral-7B 数据集训练或性能复现。
