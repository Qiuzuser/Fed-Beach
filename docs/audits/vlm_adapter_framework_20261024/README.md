# VLM Adapter统一框架审计（2026-10-24）

当前协议 `vlm_mistral_adapter_fp32_v2`，三种方法共用原生双骨干加载、Adapter结构、FP32主参数/BF16计算、
四折数据、答案token累积、生成与原始预测、训练循环、选模、恢复和汇总。
具体配置与运行命令见[统一框架](../../VLM_UNIFIED_ADAPTER.md)。

| 方法 | 选模及早停 X | 聚合 | 私有状态 |
|---|---|---|---|
| FedAvg＋Adapter | G_val | 训练QA数加权Adapter+Projector | 每客户端独立Adam状态 |
| Ditto–Adapter | P_val | 仅w按训练QA数加权 | 完整v_i（含Projector）及两分支独立Adam状态 |
| FedDG-GA–Adapter | G_val | 源validation反馈更新下一轮动态权重 | 每客户端Adam状态；服务器GA权重及反馈链 |

本版按用户最后一版要求采用按角色选模；G/P平均仅记录为诊断项。
旧v1的平均选模结果留在原目录，不加载为v2 checkpoint，不跨协议合并四折结果。

## 本次补齐

- 三方法统一目标映射、v2输出目录和协议身份；记录激活重计算配置。
- 共用完整参数/优化器恢复校验：FP32、形状、全部moment、step、学习率进度、训练/通信计数。
  Ditto私有状态和GA反馈仍各自完整保存，方法机制未替换。
- 验证原生Projector的两层Linear/GELU/bias及维度，注入前拒绝结构错误；三种方法初值对齐。
- 统一参数报告额外区分训练逻辑参数、物理复用参数、单次推理参数，Ditto不掩盖第二分支成本。
- `run_vlm_adapter_benchmark.sh`默认预览全部Adapter队列；根启动器支持`adapter`范式选项。
- Markdown/CSV/JSON汇总All/Open/Closed、样本数、最佳/停止轮、Params、通信与显存；
  按协议版本分组，排除smoke，部分折明确标记partial，拒绝混合模型/数据清单/源码/基础配方。
  不同折允许选择不同的学习率倍率；兼容其它范式的冻结Projector配置。

## 验证记录

| 检查 | 结果 |
|---|---|
| 统一框架、三方法、LoRA共享流程、启动器 | **109 passed**，[日志](regression.txt) |
| 最终跨折比较修正后的统一框架/共享汇总 | **50 passed**，[日志](summary_checks.txt)；与上述集合部分重合，不相加 |
| 三方法×Med/NeXT原生CPU小模型 | **6 passed**，[日志](native_cpu.txt) |
| 三方法×Med/NeXT原生CUDA小模型 | **6组通过**，逐组JSON见下方 |

验证包括：三方法相同Adapter/Projector初值、精确冻结范围、原生Decoder残差、BF16前向与FP32梯度/矩、
checkpointing重计算梯度一致性、答案token归一化、聚合后G/P模型路由、Ditto私有Projector保留、GA反馈时序，
以及greedy结果与原生实现一致。
选模测试特意令Ditto首轮G较高、次轮P微涨，确认选中P最大轮；小于0.001的新高保存best但不清零早停计数。
实际循环验证平局保留早轮、至少50轮、40次不改善后早停、同一best checkpoint评价test/U。
损坏checkpoint、旧协议、跨折混合模型/数据/源码/配方均被拒绝；恢复前不会改写当前参数。

| 方法 | Med CUDA | NeXT CUDA |
|---|---|---|
| FedAvg | [记录](fedavgadapter_vlm_llava_med_cuda.json) | [记录](fedavgadapter_vlm_llava_next_cuda.json) |
| Ditto | [记录](ditto_vlm_llava_med_cuda.json) | [记录](ditto_vlm_llava_next_cuda.json) |
| FedDG-GA | [记录](feddgga_vlm_llava_med_cuda.json) | [记录](feddgga_vlm_llava_next_cuda.json) |

CUDA使用物理GPU2与小尺寸随机CLIP/Mistral，固定官方Tokenizer/Processor。
Med视觉token为576；NeXT宽/高图像样例为876/1584。
原生GA探测注入合成反馈分数，逐题源validation评分接入与动态权重恢复另由端到端测试覆盖。
这些结果验证实现，不代表完整7B真实任务性能、收敛轮数或部署显存。

## 可核对的配置与资产

- [完整实验计划](experiment_plan.json)：24个“方法×骨干×折”组合、72个LR候选，仅生成计划未执行正式训练。
- [六组方法/骨干协议](protocols.json)，[实现SHA256](implementation.json)，[环境和固定权重状态](environment.json)。
- [数据清单来源](data_provenance.json)：当前manifest SHA256与既有四折数据审计一致；本次未修改数据及排重规则。

环境为Python3.10、Torch2.6+cu124、Transformers4.36.2。
两个固定7B模型和CLIP视觉塔的资产清单仍为`complete=false`，正式启动会拒绝不完整权重。
本次未下载完整权重，未启动正式200轮训练，也未生成真实G/P/U成绩。
