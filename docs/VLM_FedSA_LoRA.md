# FedSA-LoRA-LLaVA†：官方 LLM 配方与平均 B 的全局模型

入口为 `--alg fedsalora_vlm`。† 表示本项目的 LLaVA 联邦适配：保留 FedSA 的共享 A、私有 B 机制，扩展至 Mistral 全部层七类线性投影，额外训练并聚合 Projector，用可见客户端 B 的算术平均构造 G/U 模型。原文没有直接提出这一 VLM 组合。

## 依据和默认参数

- 论文：`/data/zlh/thesis/CLIP/FedSA.pdf`，Selective Aggregation for Low-Rank Adaptation in Federated Learning，ICLR 2025。§4.1 定义 A/B 均训练、仅 A 共享；§5.3 的生成实验采用 LLaMA3-8B、GSM8K/CodeSearchNet。
- 官方仓库：`/data/zlh/code/CLIP/FedSA-LoRA`，commit `5e616a06e806a8804e09820ddebfcbd2363f0a2f`。
- 本次采用 `federatedscope/llm/yamls/fedsa-lora.yaml` 的生成配置：`lr=0.005`，`r=8`，`lora_alpha=16`，`lora_dropout=0.05`。不是 GLUE MNLI 配置中的 `lr=0.02`。
- `federatedscope/core/configs/cfg_training.py` 默认优化器是 SGD，scheduler 为空、warmup=0、grad_clip=-1；未指定 momentum/weight_decay，使用 PyTorch 默认 0/0。
- `federatedscope/llm/trainer/trainer.py:_hook_on_fit_start_init` 在每次本地训练时重新创建优化器。`core/aggregators/clients_avg_aggregator.py` 按客户端返回的样本数加权，默认 `ignore_weight=False`。
- `llm/model/adapter_builder.py` 使用 PEFT `LoraConfig(task_type=CAUSAL_LM)`；依赖固定 `peft==0.12.0`。其默认为 alpha/r 缩放、A Kaiming uniform、B 为零。论文文字写 A 为 Gaussian，这里以实际发布代码为准。

| 项目 | 修正后的配置 |
|---|---|
| CLIP 视觉塔 | 全冻结，保留官方 no_grad 视觉前向 |
| Mistral 原始参数 | 全冻结，包括 embedding、norm、lm_head |
| LoRA 位置 | 所有层 q_proj/k_proj/v_proj/o_proj/gate_proj/up_proj/down_proj |
| r / alpha / 缩放 | 8 / 16 / alpha÷r=2 |
| dropout | 0.05，各投影独立采样，仅低秩支路；eval 关闭 |
| mm_projector | 全参数训练，使用与 LoRA 相同的 SGD/lr |
| 优化器 | SGD，lr=0.005，momentum=0，weight_decay=0，nesterov=False |
| 生命周期 | 每客户端每轮重建，轮内复用；无动量历史需恢复 |
| 学习率日程 / 梯度裁剪 | 无 / 无；非有限 loss 或梯度直接报错 |
| 损失 | 回答 token 的因果交叉熵 |
| 模型精度 | 非量化 BF16；没有引入 8-bit 优化器 |
| 预算 | batch=16，1 本地 epoch，最多200通信轮 |
| 选模 / 指标 | 每5轮验证，X严格最大保存；EM-ACC；patience=8、min_delta=0.001、至少50轮 |

官方 LLM 配置是三个 IID GSM8K 客户端、100轮、每轮30个 batch、batch=1、seed=123、FP16，默认 LoRA 目标是 Q/V。六个 SLAKE 可见客户端、固定 VQA-RAD 泛化域、中英文数据、200轮/1 epoch/batch16、BF16、七类投影与 Projector 都属于本项目的适配约定。lr=0.005 是发布代码默认值，不宣称已经在医学 VQA 上调至最优。

## 聚合、G/P/U 和通信

可见训练客户端集合为 V，训练问答记录数为 n_i。每轮分别本地更新 A_i、B_i、Projector_i，然后：

```text
A_global         = Σ(i∈V) n_i/Σ(j∈V)n_j · A_i
Projector_global = Σ(i∈V) n_i/Σ(j∈V)n_j · Projector_i
广播 A_global、Projector_global；保留每个客户端自己的 B_i。

每次完整评估：B_global = Σ(i∈V) B_i / |V|
G/U：冻结骨干 + A_global + B_global + Projector_global
P_i：冻结骨干 + A_global + B_i      + Projector_global
```

平均 B 是**算术平均**，不使用 n_i 权重，也不是先平均各客户端 `B_i @ A_i`。VQA-RAD 仅为独立未见数据加载器，没有客户端模型，不参与 A/Projector 聚合或 B 收集。

G 验证、G 测试及 U 复用当前评估事件的 B 快照；直接调用 server_eval 时也会在必要时准备 B，避免使用过期或初始的 B。客户端训练、聚合及状态加载会使旧快照失效。服务器评估不会覆盖已保存的私有 B，下一次客户端训练重新加载自己的状态。

训练通信只上传/下发 A 与 Projector。每次评估额外收集所有可见客户端 B 一次，按张量实际精度计入 `upload_bytes` 和 `evaluation_upload_bytes`；该次多次 G/U 调用不重复收集。B 不广播。按此改造，B 会因评估上传，不能再声称其从不离开客户端。

## checkpoint 和可追溯性

checkpoint 保存服务器 A/Projector/平均 B、全部客户端 A/Projector/私有 B、评估快照就绪状态、随机数状态，以及原有选模与效率状态。SGD 无动量且每轮重建，因此不需要跨轮优化器历史。配方、微调范围和训练样本数进入指纹与结果文本；旧 Q/V-only + AdamW 配方不能续训为本方法。

请使用独立目录：

```bash
VLM_SAVE_DIR=./VLM_v3/fedsalora_llava_v1 \
  bash run_vlm_benchmark.sh 0 fedsalora_vlm
```

基础冻结权重仍由相同 `model_name` 加载。保存 RNG 不保证多 GPU 并发次序变化时逐位复现。已有 FedAvg+LoRA、FFA-LoRA 的默认优化配方不受本次 FedSA 修正影响。

## 验证范围

CPU 回归覆盖七类注入与冻结、不同训练样本数下 A/Projector 加权与 B 算术平均、私有 B 保留、评估上传计数及快照刷新、SGD 与独立参考训练逐张量一致、断点恢复后的下一轮参数和通信量一致、旧 checkpoint 拒绝。

真实 LLaVA-Mistral + CLIP 小模型在 CPU FP32/BF16、开启 gradient checkpointing 下完成前向/反向测试：全部层七类投影 A/B 有有效梯度，Projector 有梯度，CLIP 和原始 Mistral 参数无梯度且不变；B/Projector 实际更新，FP32 下 A 也更新，eval 重复输出一致。BF16 参数下很小的 SGD 更新可能被舍入，因此不能把“梯度非零”描述成每一步的每个 BF16 权重都发生可见变化。

本次验证不包含完整 Mistral-7B 数据集训练或正式性能结果。
