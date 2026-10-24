# 数值精度协议与实现核查

实现核查日期：2026-10-21；2026-10-22 补充近期 VLM 论文及官方实现依据。数值探针使用核查时 shell 的 PyTorch 2.10.0+cu128，在 CPU 上运行。

本文件确定后续统一实验建议采用的精度口径，并记录当前实现的差异。文档不代表训练入口已经完成迁移；现有结果仍须按实际运行配置描述。

## 统一精度口径

CLIP、SAM：非量化 FP32 训练，关闭 autocast/AMP 和 TF32。

VLM：非量化 BF16/FP32 混合精度训练。主要矩阵计算采用 BF16，可训练参数的持久主副本及优化器浮点状态保持 FP32。不要写成“模型的所有张量均采用 BF16”。

| 项目 | CLIP / SAM | VLM |
|---|---|---|
| 量化 | 不使用 INT8/INT4/NF4 等量化训练 | 不使用 INT8/INT4/NF4 等量化训练 |
| 冻结骨干 | FP32 | 可存储为 BF16；冻结参数无需为更新额外建立 FP32 主副本 |
| 可训练参数 | FP32 | 持久 FP32 主副本；可另有用于计算的 BF16 视图或副本 |
| 主要前向/反向矩阵计算 | FP32 | BF16；不将所有算子强制为 BF16 |
| AMP / autocast | 关闭，训练和评估一致 | 使用 BF16 autocast 或满足相同精度契约的显式混合精度实现，不使用 FP16 autocast |
| 参数梯度与梯度累积 | FP32 | 优化器接收 FP32 梯度，跨 micro-batch 累积采用 FP32；反向内部计算仍可为 BF16 |
| 损失与敏感归约 | FP32 | CE、KL、对比相似度、大规模正则及其归约采用 FP32；自定义算子必须显式核查 |
| 优化器更新 | FP32 | FP32 主副本上执行更新 |
| 优化器浮点状态 | FP32 | Adam/AdamW 的一、二阶矩及 SGD 动量等均为 FP32；无动量 SGD 没有这些历史状态 |
| GradScaler | 不使用 | BF16 主协议不使用；BF16 的范围与 FP16 不同 |
| TF32 | 矩阵乘法和 cuDNN 均关闭 | 对 FP32 运算同样关闭；这不会禁用 BF16 Tensor Core 计算 |
| 验证与推理 | 同训练的 FP32 模型计算精度 | 使用最佳 FP32 主副本派生的 BF16 计算权重，固定同一推理精度 |
| 训练恢复 | 保存 FP32 权重及方法规定的完整状态 | 保存完整 FP32 主副本和需要保留的 FP32 优化器状态，不能只保存 BF16 计算副本 |

原方法规定的优化器种类、学习率和优化器生命周期独立于数值精度。每轮重建优化器不意味着允许丢弃参数主副本的 FP32 有效位。方法必须替换共享参数时，应从确定的服务器状态更新主副本；私有参数按方法规则保留。整数计数、bool 掩码和算法明确需要的 FP64 求解器不必强制转成 FP32。

服务器聚合建议使用 FP32 累加。通信张量的实际 dtype 必须单独记录并按实际字节计费；BF16 前向不自动意味着 BF16 通信。若通信有意使用 BF16，须标明这项额外的舍入，不能把 BF16 通信副本称为完整 FP32 恢复主副本。

## 文献和官方文档依据

1. [Micikevicius et al., Mixed Precision Training, ICLR 2018](https://arxiv.org/abs/1710.03740)：提出持久保存 FP32 权重副本，在该副本上更新，再生成低精度计算副本。论文主要讨论 FP16，不能直接用它断言 BF16 也必须 loss scaling。
2. [Kalamkar et al., A Study of BFLOAT16 for Deep Learning Training, 2019，§3、Figure 1、§4.4](https://arxiv.org/html/1905.12322v3)：明确 BF16 计算路径、FP32 权重更新副本及宽动态范围；支持 BF16 训练通常不需要 FP16 式 loss scaling。本文没有证明该协议对当前三个医学任务必然优于其他精度配置。
3. [PyTorch 2.10 AMP 文档](https://docs.pytorch.org/docs/2.10/amp.html)：autocast 按算子选择计算类型；AMP 与 GradScaler 为可分离组件。仅设置参数为 float32 不会阻止 autocast 将计算切换到低精度。
4. [PyTorch 2.10 CUDA semantics：TF32](https://docs.pytorch.org/docs/2.10/notes/cuda.html#tensorfloat-32-tf32-on-ampere-and-later-devices)：TF32 可以在 FP32 张量运算内部降低输入尾数精度。因此“FP32 张量”与“关闭 TF32 的 FP32 计算”需要分别记录。
5. [PyTorch 2.10 FSDP MixedPrecision 文档](https://docs.pytorch.org/docs/2.10/fsdp.html#torch.distributed.fsdp.MixedPrecision)：明确区分前向/反向参数精度、梯度归约精度、优化器更新时的完整精度及 checkpoint 精度。FSDP 是可选实现方式，并非本项目已启用的事实。

关闭 TF32 是为本综述确定可解释、统一的 FP32 基准，不意味着已有研究要求所有深度学习实验都关闭 TF32。数值精度统一也不等于跨 GPU 或软件版本逐位确定性。

## 近期 VLM 论文依据（2026-10-22 补查）

优先以 Molmo 的精度消融与实现细节作为 VLM 依据，以 Prismatic 的系统实证研究作为补充。优化器状态的具体实现再引用官方代码和框架文档，不把“论文写了 BF16”自动解释为“所有状态都是 BF16”或“已经提供 FP32 主副本”。

| 来源 | 核对到的内容 | 支持范围 |
|---|---|---|
| **Molmo and PixMo: Open Weights and Open Data for State-of-the-Art Vision-Language Models，CVPR 2025** | 完整版附录 A.3、Figure 8：使用 BF16 AMP 执行多数运算；权重和梯度归约保持 FP32。降低后两者的精度会使其训练损失变差；LayerNorm 与 RoPE 显式使用完整精度 | 直接支持将 BF16 计算与 FP32 持久权重、梯度归约分开，且包含精度消融。不能把该结果扩展为所有模型必然同样退化。[会议页](https://openaccess.thecvf.com/content/CVPR2025/html/Deitke_Molmo_and_PixMo_Open_Weights_and_Open_Data_for_State-of-the-Art_CVPR_2025_paper.html)、[完整版](https://arxiv.org/html/2409.17146v2) |
| **Prismatic VLMs: Investigating the Design Space of Visually-Conditioned Language Models，ICML 2024** | §2、附录 A.2 明确采用 FSDP 与 BF16 mixed precision，附录 A.3 使用 AdamW；官方 FSDP 实现明确 `param_dtype` 是前向/反向计算精度 | 支持在 7–13B VLM 研究中使用 BF16 混合精度。其梯度归约精度可以配置，默认并非全部 FP32，不能声称本协议完全照搬它。[会议页](https://proceedings.mlr.press/v235/karamcheti24a.html)、[全文](https://arxiv.org/html/2402.07865v1)、[FSDP 源码](https://github.com/TRI-ML/prismatic-vlms/blob/main/prismatic/training/strategies/fsdp.py) |
| **NVIDIA Megatron Bridge：Mixed Precision Training，官方实现文档** | Half-Precision Training 明确 BF16/FP16 计算副本与 FP32 master parameters、optimizer states 分离；示例采用 FP32 gradient reduction | 直接补充优化器状态与主副本的实现依据。这是框架文档，不是论文。[文档](https://docs.nvidia.com/nemo/megatron-bridge/latest/training/mixed-precision.html#half-precision-training) |
| **Efficient multimodal large language models: a survey，Visual Intelligence 2025** | 讨论 PEFT、优化器内存和量化等效率技术；本次未核实到对前向、主副本、优化器状态三者给出统一 dtype 规定 | 可用于效率研究背景，不宜作为本协议具体 dtype 的唯一依据。[综述](https://link.springer.com/article/10.1007/s44267-025-00099-6) |

Molmo 的官方训练脚本进一步给出可复核的设置：

- [多任务微调脚本](https://github.com/allenai/molmo/blob/main/launch_scripts/train_multitask_model.py)：`precision="amp_bf16"` 与 `FSDPPrecision.float` 同时启用。
- [精度配置实现](https://github.com/allenai/molmo/blob/main/olmo/config.py)：`FSDPPrecision.float` 对应 `param_dtype`、`reduce_dtype`、`buffer_dtype` 为 `torch.float32`；实际前向另由 BF16 autocast 控制。
- [训练前向](https://github.com/allenai/molmo/blob/main/olmo/train.py) 使用 autocast；[优化器](https://github.com/allenai/molmo/blob/main/olmo/optim.py) 的 AdamW 继承 PyTorch AdamW。因此“FP32 参数配合标准 AdamW 保存 FP32 一、二阶矩”由实现支持，不是把论文未明说的状态精度当作原文引述。

TF32 必须单独表述：[LLaVA 官方 LoRA 微调脚本](https://github.com/haotian-liu/LLaVA/blob/main/scripts/v1_5/finetune_lora.sh) 同时配置 `--bf16 True` 和 `--tf32 True`。这说明 VLM 的 BF16 混合精度与 TF32 开关是不同选项；本协议为减少额外数值差异而统一关闭 TF32，是实验设计选择，并非所有 VLM 论文共同要求。

建议论文写法：

> CLIP 和 SAM 采用非量化 FP32 训练，并禁用自动混合精度及 TF32。VLM 参考 Molmo 与 Prismatic 的混合精度训练实践，主要计算使用 BF16，可训练参数的持久主副本、优化器浮点状态及梯度累积保持 FP32，敏感计算采用 FP32；冻结参数不建立不必要的优化器状态。所有方法使用相同精度规则，通信与显存按实际数据类型和驻留状态统计。

这段文字描述目标协议；仅补充引用不会使现有代码或旧实验结果自动满足它。

## TF32 配置方式

当前核查环境为 PyTorch 2.10。新接口示例：

```python
torch.backends.fp32_precision = "ieee"
torch.backends.cuda.matmul.fp32_precision = "ieee"
torch.backends.cudnn.fp32_precision = "ieee"
torch.backends.cudnn.conv.fp32_precision = "ieee"
torch.backends.cudnn.rnn.fp32_precision = "ieee"
```

旧版本可使用 `torch.backends.cuda.matmul.allow_tf32 = False` 与 `torch.backends.cudnn.allow_tf32 = False`。官方文档不支持混用新旧接口；已有入口采用旧接口时，应整体迁移，不要叠加两套配置。

CLIP/SAM 的模型参数、输入及所有训练/评估调用还需保证 FP32，并禁用 autocast；仅关闭 TF32 不会关闭 BF16 autocast。VLM 的 FP32 主副本不可直接用 `.bfloat16()` 原地替换。

## 当前实现核查

以下为代码检查结果；没有据此宣称现有训练已经执行了新的统一协议。

| 范围 | 当前实际行为 | 与目标协议的差异 |
|---|---|---|
| SAM | `main_sam.py` 明确将 matmul/cuDNN 的 `allow_tf32` 设为 False；当前 SAM 路径采用 FP32，未见 autocast | 与 FP32 目标口径一致 |
| CLIP | `util/clip/training.py:clip_autocast` 在 CUDA 上启用 BF16 autocast，且多种算法及评估调用此函数 | 当前属于混合精度，不能将既有结果标成关闭 AMP 的 FP32 |
| VLM 全参数 FedAvg、FedAvg+LoRA | 模型/可训练参数默认 BF16，直接交给普通 PyTorch AdamW | 无持久 FP32 参数主副本；普通 AdamW 状态也不会因“BF16微调”自动变成 FP32 |
| VLM FedSA | `fedsa_update_precision` 默认 `bf16`；显式选择 `fp32` 时使用 `FP32MasterSGD`，并导出 FP32 客户端参数快照 | 需按实际启动参数区分；不能将可选路径当作所有运行的默认行为 |
| legacy VLM PEGO | step 前临时将参数/梯度转 FP32，之后恢复 BF16；Adam/AdamW 状态可保持 FP32 | FP32 优化器算术不等于持久 FP32 权重主副本 |
| VLM PromptFL / FedPGP / TRIP | 提示、提示因子或专家参数保持 FP32，前向可微转换到 BF16；优化器相应浮点状态为 FP32 | 提示参数路径符合目标；这不意味着尚未启用的“Prompt+训练Projector”也已符合 |
| legacy VLM Selective Layer FT | 本地 step 临时转 FP32，之后模型参数回到 BF16 | 没有保留持续累积微小更新的 FP32 权重主副本 |
| VLM SPIDER | 本地训练期间存在 FP32 主副本、Adam 状态及重要性统计；轮末通过模型参数导出 BF16 快照 | 本地更新符合，但 FP32 主副本不能完整跨轮保存/聚合；需要区分轮内和轮间精度 |
| VLM / CLIP 的 TF32 入口 | 未见与 SAM 等价的统一显式关闭配置 | 需要显式配置和记录，不能依赖运行环境默认值 |

相关源码：

- [SAM 入口](../main_sam.py)、[CLIP autocast](../util/clip/training.py)。
- [VLM 模型加载与提示参数](../network/VLM/llava_med.py)、[通用 VLM 本地训练](../util/vlm/training.py)。
- [FedAvg+LoRA](../alg/VLM/fedavglora_vlm.py)、[FedAvg](../alg/VLM/fedavg_vlm.py)、[PEGO 临时 FP32 更新](../alg/VLM/fedpego_vlm.py)。
- [FedSA 主副本实现](../util/vlm/fp32_sgd.py)、[FedSA 状态处理](../alg/VLM/fedsalora_vlm.py)。
- [SPIDER 更新](../network/VLM/spider_vlm.py)、[SPIDER 轮末快照](../alg/VLM/spider_vlm.py)。

## 小型数值核验

本次仅在 CPU 上验证数据类型和更新舍入行为，没有启动完整模型实验。

普通 PyTorch AdamW 接收 BF16 参数并完成一次 step 后，当前环境得到：

| 张量 | dtype |
|---|---|
| 参数 | BF16 |
| `exp_avg` | BF16 |
| `exp_avg_sq` | BF16 |
| `step` 计数张量 | FP32 |

这个结果说明检查 `step` 是 FP32，不能推出 Adam 的一、二阶矩也是 FP32。

另取初值为 1 的标量权重，每步梯度为 1、学习率为 1e-4，执行 100 次 SGD 更新：

| 更新方式 | 最终值 |
|---|---:|
| 直接更新 BF16 参数 | 1.0 |
| 每步从 BF16 转成 FP32 更新，再存回 BF16 | 1.0 |
| 持久 FP32 主副本 | 0.98999834 |
| 从该主副本生成的 BF16 计算副本 | 0.98828125 |

该例仅说明小更新累积机制，不代表真实模型一定发生相同程度的误差，也不能由此解释某个方法的实验排名。

## 实现迁移的核验要求

1. 在一次真实 optimizer step 后检查参数、梯度、优化器状态的 dtype；不能只看加载参数或配置字符串。
2. 检查客户端切换、聚合广播、checkpoint 保存恢复后，FP32 主副本及应保留状态是否仍完整；不同客户端不得共享动量状态。
3. 将 BF16 计算副本与 FP32 恢复状态分开；对声明严格冻结的参数保证不产生参数更新。
4. 精度协议、软件版本和 TF32 配置写入结果与断点元数据。精度迁移后使用新的结果目录和兼容性指纹，旧结果不自动升级。
5. 效率统计包括主副本、优化器状态和必要的额外模型；全参数 VLM 的分片/offload 若被采用，需单独报告，不能假定当前单卡配置可容纳新协议。

当前三种 VLM Adapter（FedAvg、Ditto、FedDG-GA）均采用持久 FP32 可训练参数、梯度累积、AdamW一二阶矩，BF16 autocast 与关闭 TF32；详见[统一Adapter](VLM_UNIFIED_ADAPTER.md)。表中其他legacy路径的历史审计不代表统一框架。

当前FedSPU-LLaVA使用原生双骨干入口，候选主参数/客户端历史/活动梯度/AdamW状态均FP32，BF16 autocast、TF32关闭；AdamW每轮重建而累计调度保留，详见[FedSPU](VLM_FedSPU.md)。

VLM Full FT/LoRA v2与Prompt v2均在原生双骨干入口执行BF16 autocast，保持FP32可训练参数/累积梯度/AdamW矩并关闭TF32；Prompt三种方法的Projector均完整训练。上表关于旧入口的审计不代表v2框架。
