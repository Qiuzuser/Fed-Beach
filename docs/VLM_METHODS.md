# 当前 VLM 实验方法（13种）

基线为 **FedAvg 全参数训练**（`fedavg_vlm`）：训练 CLIP Vision Encoder、multimodal projector 和完整 Mistral-7B。其余12种方法按研究设定整理如下。

| 微调范式 | Global | P | U |
|---|---|---|---|
| LoRA | FedAvg + LoRA (`fedavglora_vlm`) | FedSA-LoRA-LLaVA† (`fedsalora_vlm`) | FedAvg + PEGO-LLaVA† (`fedpego_vlm`) |
| Prompt | PromptFL-LLaVA (`promptfl_vlm`) | FedPGP-LLaVA† (`fedpgp_vlm`) | TRIP-LLaVA† (`trip_vlm`) |
| Adapter | FedDAT-LLaVA† (`feddat_vlm`) | C2A-LLaVA (`c2a_vlm`) | FedSDAF-LLaVA† (`fedsdaf_vlm`) |
| Selective | Selective Layer FT-LLaVA† (`selectivelayer_vlm`) | SubFLOT‡-LLaVA† (`subflot_vlm`) | FedAvg + SPIDER‡ (`spider_vlm`) |

列名是实验分组，每种方法仍统一记录 G/P/U/O 和效率指标。†/‡ 对应联邦迁移或结构化改造，具体含义与原论文差异以各方法说明为准。

## 训练位置及复现说明

- LoRA：冻结 CLIP，Mistral 全部层 Q/K/V/O、gate/up/down 上的 LoRA 与完整 projector 训练。[FedAvg+LoRA](VLM_FedAvg_LoRA.md)、[FedSA](VLM_FedSA_LoRA.md)、[PEGO](VLM_FedAvg_PEGO.md)。
- Prompt：冻结 CLIP、projector、Mistral 全部原始参数，仅学习 LLM 输入 Soft Prompt。[PromptFL](VLM_PromptFL.md)、[FedPGP](VLM_FedPGP.md)、[TRIP](VLM_TRIP.md)。
- Adapter：冻结 CLIP 与 Mistral 原始参数，在每层 FFN 后训练方法规定的 Adapter/融合组件，并完整训练 projector。[FedDAT](VLM_FedDAT.md)、[C2A](VLM_C2A.md)、[FedSDAF](VLM_FedSDAF.md)。
- Selective：冻结 CLIP，只训练 projector 和各方法选中的 Decoder 原始参数。[Selective Layer FT](VLM_Selective_Layer_FT.md)、[SubFLOT](VLM_SubFLOT.md)、[SPIDER](VLM_SPIDER.md)。
- 全参数基线：[FedAvg](VLM_FedAvg.md)。

## 运行

```bash
# 全部13种方法，依次运行
bash run_vlm_benchmark.sh 0,1 all

# 单独一种方法
bash run_vlm_benchmark.sh 0 spider_vlm
```

模型、数据、输出目录及解释器通过 `VLM_MODEL`、`VLM_DATA_ROOT`、`VLM_SAVE_DIR`、`VLM_PYTHON` 配置。方法之间串行；全参数 FedAvg 使用第一张指定GPU，其他方法在指定GPU之间分配客户端。命令本身不会自动检查资源是否足够，具体显存需按模型和方法测量。

协议继续为非量化 BF16、最多200轮、本地epoch1、batch16、每5轮验证；SLAKE六个可见客户端，VQA-RAD仅用于U评估，按可见验证X选模。清理没有修改这13种方法的优化器、学习率、聚合规则和训练目标。

13种方法统一每10轮覆盖保存最新 `_last.pth`（`--checkpoint_every 10`），正常结束或早停轮补存。每5轮验证及最后一轮验证时，X严格创新高立即保存最佳 `.pth`；训练loss仍每轮记录。最新权重保存不要求该轮验证，保存间隔不进入训练配置指纹，已有兼容checkpoint仍可续训。

## 旧方法与兼容性

2026-09-25将 VLM Zero-shot、FFA-LoRA、FedPepTAO、LLM-Adapter、BitFit、旧FedSelect及Surgical FT移出活动代码。入口不再接受这些方法，也不接受其专属参数。旧算法及清理前模型快照见[归档目录](../archive/retired_vlm_20260925/README.md)；归档不会被当前注册器、启动器或默认测试发现加载。

当前13种方法的参数名、state_dict结构和checkpoint默认配置指纹保持兼容。旧方法专属字段只在指纹计算中补回历史默认值，避免仅清理无效CLI参数就导致现有运行无法续训。如果曾手动修改这些与当前方法无关的旧参数，原checkpoint仍会按配置不一致拒绝恢复，不会绕过校验。

`VLM/` 等历史目录的结果表、loss曲线以及所有数据、checkpoint均保留；历史结果不会自动成为当前算法的结果。2026-10-09 清理了旧 `VLM/logs/` 中的 Slurm 原始日志及当前实验的失效运行文件，详见[实验文件说明](VLM_ARTIFACTS.md)。CLIP方法不在此次VLM方法清理范围内。
