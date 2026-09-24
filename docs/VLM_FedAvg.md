# VLM FedAvg 全参数微调核对

本方法是 `FedAvg + Full FT`：解冻 LLaVA-Med v1.5 中完整 CLIP **视觉编码器**、
两层 MLP Projector 和 Mistral-7B（包括词嵌入、全部 decoder blocks、最终 norm、lm_head）。
这里没有独立的 CLIP 文本塔。不添加 CoVFT 的 CVE/CoMoE 模块。

## 依据与适配边界

- [CoVFT 论文](https://arxiv.org/abs/2603.21077)，第 4 节的 Full fine-tuning 基线。
- 官方仓库核对版本：`039c8dba811825192dc801b273aefa0b7509add9`。
- [Full-FT 启动配置](https://github.com/weeknan/CoVFT/blob/039c8dba811825192dc801b273aefa0b7509add9/scripts/v1_5/finetune_fullft_vfm.sh)。
- [训练参数与解冻逻辑](https://github.com/weeknan/CoVFT/blob/039c8dba811825192dc801b273aefa0b7509add9/llava/train/train.py)：
  `optim=adamw_torch`；`vfm_tuning_type == fullft` 时全部参数 `requires_grad=True`。
- [优化器实现](https://github.com/weeknan/CoVFT/blob/039c8dba811825192dc801b273aefa0b7509add9/llava/train/llava_trainer.py)：
  使用 Transformers Trainer 的 AdamW 参数配置。

原文基于 LLaVA/Vicuna、集中式 instruction tuning；这里保留 LLaVA-Med/Mistral、
SLAKE 六客户端、固定 VQA-RAD 未见域，以及已有验证选模规则。
因此只能说参考其 **Full-FT 基线的范围与优化配方**，不能称为完整复现 CoVFT 方法。

## 实际配置

| 参数 | 本项目 Full-FT 默认值 |
|---|---|
| 模型权重 | BF16，非量化；未使用 4/8-bit 模型加载 |
| 优化器 | `torch.optim.AdamW`，不再是 `AdamW8bit` |
| 学习率 | `2e-5`，视觉、Projector、LLM 相同 |
| betas / epsilon / weight decay | `(0.9, 0.999)` / `1e-8` / `0` |
| 梯度裁剪 | 全部可训练参数的全局范数，阈值 `1` |
| 学习率日程 | 按每客户端累计本地更新步数，3% warmup 后 cosine 衰减 |
| 优化器生命周期 | 每个客户端每通信轮清空 Adam 状态，轮内 batch 共用 |
| 最大轮数 / 本地 epoch / batch | `200 / 1 / 16`，沿用 benchmark 预算 |
| 视觉特征 | 原模型的倒数第二层 patch tokens，保留 CLIP/LLaVA 预处理 |
| 聚合 | 按本地训练 **问答记录数** `n_i / sum(n_j)` 聚合三部分全部可训练参数 |
| 聚合精度 | CPU FP32 累加，转回参数原始 dtype（默认 BF16）后广播 |
| GPU 使用 | 第一张可见 GPU 上一份模型，各客户端按编号串行训练 |

官方集中式配置为 1 epoch、每 GPU batch 8、梯度累积 8、两张 GPU，总 batch 128；
没有照搬到联邦 benchmark。200 轮 × 本地 1 epoch、batch 16 和每轮重置 Adam
都是联邦适配选择，不是 CoVFT 的官方联邦设置。调度总步数为
`iters * len(client_train_loader)`，warmup 步数向上取整；早停时日程提前终止。
恢复时由已完成轮数重建调度位置，改变最大轮数会改变日程，因此不能兼容恢复。

`fullft` 允许视觉塔全部参数训练，且视觉前向不再被 LLaVA 的 `@torch.no_grad()` 截断。
保留官方 `mm_vision_select_layer=-2` 的结果是：最后一个视觉 block 和未用于 patch 输出的
post-layernorm 不在 VQA loss 的计算路径中，梯度仍为 None。这与冻结整个视觉编码器不同；
不能宣称视觉塔每个参数在每个 batch 都实际更新。若改成最后层输出，会改变预训练
Projector 的输入分布，属于另一个实验变体。

## 修正内容与验证

旧实现只训练 Projector + LLM，视觉塔保持冻结；仅解冻参数也会被外部 LLaVA 视觉
`forward` 的 `no_grad` 截断。新版仅在 Full-FT 实例中绑定可求导视觉前向，保留原有
feature selection、参数名称和评估时的 `no_grad` 行为，并为视觉塔启用梯度检查点。
其余 PEFT 模式仍冻结 CLIP。

旧基础类按客户端等权聚合，且首轮空 optimizer state 会跳过恢复，使共用模型的后续
客户端继承前一客户端的 Adam 状态。Full-FT 改为训练样本加权、显式每轮重置 Adam，
不保存跨轮动量。非有限训练 loss 或梯度直接报错，不继续聚合失败的本地结果。

Params、Comm 和 checkpoint 自动包含视觉参数。Full-FT 的客户端／服务器快照在
广播后共享只读 CPU 张量，载入模型时复制，训练完成后替换本地快照；检查点可复用
相同存储，避免重复保存多份相同的 7B 权重。显存只统计实际参与训练的 GPU 0。
该实现没有启用 DeepSpeed ZeRO/FSDP，也没有声称单卡一定能容纳 batch 16 的全部样本。

配置、训练样本数和实现版本写入 checkpoint 与最终结果文本，并进入恢复指纹。
缺少视觉参数的旧权重禁止作为新版 Full-FT 状态加载；旧结果仍是“冻结视觉塔”的历史实验。
新版权重名为 `fedavg_vlm_seed<seed>.pth`，不再带无关的 `r8` 标记。

测试覆盖：三部分梯度、视觉 list/batch 路径、冻结前向数值一致、样本加权聚合、
客户端状态隔离、调度跨轮延续、通信计数、旧 checkpoint 拒绝。
`tests/test_vlm_fullft_integration.py` 使用真实 LLaVA-Mistral 与 CLIP 模块的随机小配置，
在 CPU 上检查 FP32/BF16 下的多模态因果 loss、梯度检查点和三个模块的实际更新。
不下载权重、不占用 GPU；这些检查不替代正式 7B 训练的显存和性能验证。

```bash
# 仅示例；本次修正不会自动启动正式实验。
VLM_PYTHON=/home/zhuanglinhao/miniconda3/envs/llava-med/bin/python \
VLM_SAVE_DIR=./VLM_v3/FedAvg_full_vision/ \
bash run_vlm_benchmark.sh 0 fedavg_vlm
```
