# VLM LoRA / Prompt v2统一框架审计（2026-10-24）

完成三种LoRA与三种Prompt的原生Med/NeXT框架更新。
LoRA协议`vlm_mistral_dual_fp32_master_v2`，Prompt协议`vlm_mistral_prompt_fp32_v2`。
配置及运行说明：[LoRA](../../VLM_UNIFIED_FULL_LORA.md)、[Prompt](../../VLM_UNIFIED_PROMPT.md)。

| 范式 | 方法 | 选模/早停X | 可训练参数（含完整Projector） |
|---|---|---|---:|
| LoRA | FedAvg-LoRA | G_val | 62,922,752 |
| LoRA | FedSA-LoRA | P_val | 62,922,752，其中22,020,096个B参数私有 |
| LoRA | FedAvg-PEGO | G_val | 62,922,752 |
| Prompt | PromptFL | G_val | 21,045,248 |
| Prompt | FedPGP | P_val | 21,061,696，其中16,448个U/V参数私有 |
| Prompt | TRIP | G_val | 21,241,856 |

## 实现核验

- LoRA保持224处原生Q/K/V/O、gate/up/down投影注入、GQA实际尺寸、rank16/4×rank4、unit scale、
  Kaiming A与零B、配对初始化、无新增可训练bias和dropout。注入前验证完整目标布局。
- Prompt固定完整可训练Projector、图像序列后16个有效浅层token及同步mask/position/labels，
  冻结Projector开关被拒绝。PromptFL提示等权；所有Projector按训练QA数加权。
- FedSA保留私有B，G/U使用临时等权平均B，不回写私有状态；FedPGP保留U/V，G/U仅共享sigma。
- TRIP预填充路由一次，后续KV cache复用；固定键和冻结预训练参考Projector保持不变。
- 六方法均使用FP32主参数/梯度/AdamW矩、BF16 autocast、TF32关闭；两组LR为1e-4/2e-5，
  3%warmup+cosine按客户端累计步数推进，clip=1，优化器状态跨轮保留。
- 选模按角色，严格小新高仍保存best而0.001只控制stop_ref；同一best checkpoint评价test/U。
  恢复前验证全部共享/私有参数、LoRA/Prompt优化器矩/step/LR、计数；缺失状态和旧协议被拒绝。
  未完成客户端/轮次不能保存或聚合，能够回退到先前完整边界。

## 验证记录

| 检查 | 结果 |
|---|---|
| 六方法框架、优化器/私有状态损坏检查、目标选模、公共流程和启动器 | 105 passed，[日志](framework_checks.txt) |
| 上述内容及共享库对Adapter/FedSPU的回归 | 154 passed / 6 skipped，[日志](regression.txt) |
| 原生CPU：两个骨干的Full FT/LoRA及Prompt组合 | 4个参数化测试通过，[日志](native_cpu.txt) |
| 原生CUDA：两个骨干的Full FT/LoRA及Prompt组合 | 4组探测通过，逐方法结果如下 |

回归集合有重合，不相加计数。6个跳过项为此前Adapter/Ditto参考对照测试，
其旧参考路径`archive/reference/VLM/code/LLM-Adapters`、`.../ditto`当前不存在；
本次LoRA/Prompt测试和原生集成检查均实际执行。

| 骨干 | LoRA / Full FT CUDA | Prompt CUDA |
|---|---|---|
| LLaVA-Med | [记录](lora_llava_med_cuda.json) | [记录](prompt_llava_med_cuda.json) |
| LLaVA-NeXT | [记录](lora_llava_next_cuda.json) | [记录](prompt_llava_next_cuda.json) |

原生检查使用固定官方Tokenizer/Processor与小型随机CLIP/Mistral，CUDA使用物理GPU2。
验证真实视觉/文本路径、可训练范围、冻结参数不变、BF16计算及FP32梯度/矩，
Prompt的Projector实际更新、固定参考不变、原始特殊token顺序及16token标签，
greedy结果与原生生成一致、超长报错、固定路由一次和完整Prompt checkpoint恢复。
这些检查不代表完整7B真实任务成绩、收敛速度或部署显存。

## 配置与计划

- [参数预算](parameter_budgets.json)：标准形状/meta模型核算224个LoRA位置；完整骨干参考量是结构估算，正式百分比以运行时原生模型为准。
- [十二组方法/骨干协议](protocols.json)、[实现文件SHA256](implementation.json)、[环境及权重状态](environment.json)。
- [完整实验计划](experiment_plans.json)：LoRA和Prompt各24个方法/骨干/折组合、各72个LR候选，共144次候选训练。
  仅生成计划，所有候选先训练/验证、选定后才评估test/U。
- `run_vlm_lora_benchmark.sh`、`run_vlm_prompt_benchmark.sh`默认预览；加`--execute`才执行。
  根启动器支持`lora`、`prompt`以及单方法名；`all`仍为含Full FT的四方法组。

两个7B模型和CLIP视觉塔的固定资产清单仍为`complete=false`，正式入口拒绝不完整权重。
本次未启动正式训练。旧v1或legacy产物保留，不恢复为v2或跨协议合并。
