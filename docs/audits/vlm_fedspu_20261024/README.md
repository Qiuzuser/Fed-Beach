# FedSPU-LLaVA实现与Selective清理审计（2026-10-24）

实现`fedspu_vlm`，入口`main_vlm_selective.py`，支持原生Med/NeXT。
原始32层Decoder神经元端点选择、完整Projector训练、贡献客户端间逐坐标QA加权、
客户端完整历史、下一轮部分下载后P评价、每轮新建AdamW与累计调度均已接入。
论文Algorithm 1及代码来源、结构映射与成本详见[方法说明](../../VLM_FedSPU.md)。

| 检查 | 结果 |
|---|---|
| FedSPU数值/源码对照、恢复、共享训练流程、保留Selective方法、旧入口清理及启动器 | 81 passed，[日志](regression.txt) |
| CLIP/VLM共享协议、旧参数指纹和注册器清理 | 11 passed，[日志](shared_protocol.txt)，使用CLIP环境的unittest执行 |
| 保留Layer FT/SPIDER的原生集成 | 5 passed，[日志](retained_native.txt)，显式提供官方Med源码路径 |
| FedSPU原生Med/NeXT CPU | 2 passed，[日志](native_cpu.txt) |
| FedSPU原生Med/NeXT CUDA | 两组通过，[Med](llava_med_cuda.json)、[NeXT](llava_next_cuda.json) |

核心测试包括与独立AdamW实现比较活动梯度累积/归一化/裁剪/更新，未选坐标不变，
与作者`spu_aggregation`矩阵分支比较贡献者加权规则，未覆盖服务器值保留、完整Projector加权，
每轮Adam step重新计数而累计学习率步数持续、私人历史不被全局评价改写、mask/RNG/参数精确恢复。
检查点缺失私人参数、错误mask、缺失RNG、未完成部分广播、残留优化器状态、错误计数及coverage均被拒绝。
未完成轮不能保存，允许恢复先前完整轮。

原生测试使用官方Tokenizer/Processor、缩小的随机CLIP/Mistral，核验没有新增模型参数、
Projector初值保持、冻结参数不变、checkpointing开启/关闭梯度一致、GQA实际结构、
部分更新和私有历史、每轮优化器重置、生成与原生greedy一致以及超长报错。
Med视觉token为576；NeXT测试样例为876/1584。CUDA使用物理GPU2。

## 预算与复现

- [标准架构预算](budget.json)：用meta模型核算32层/4096/14336/GQA32:8，未分配完整7B权重。
  p=0.25，活动LLM为436,273,152，Projector为20,979,712，总457,252,864。
- [协议快照](protocol.json)、[代码SHA256](implementation.json)、[环境和资产状态](environment.json)。
- [实验计划](experiment_plan.json)：两骨干×四折×三档LR，共24次候选，按P_val选型，只生成计划。
- 完整网络微分，FP32活动梯度/Adam工作区，原始候选FP32主参数及CPU私人历史；
  不承诺按活动比例降低反向计算量，完整历史的CPU/磁盘成本另行披露。
- 训练上下行包含活动值、完整Projector、索引；G评价临时下发全局LLM补集的额外通信也计入。

两个7B模型和CLIP视觉塔的固定资产仍为`complete=false`。未启动正式训练，
这些小模型检查不构成真实G/P/U性能、收敛轮次或完整7B显存结论。

## 清理

Selective现在只保留Selective Layer FT、FedSPU、FedAvg＋SPIDER。
删除SubFLOT的算法/模型实现、CLI/注册/启动分支、专用测试和说明，共5个专用文件；
清单及原文件SHA256见[removed_methods.json](removed_methods.json)。
更早退役的BitFit/FedSelect/Surgical FT继续被入口拒绝；历史记录、作者参考仓库和已有训练产物保留。
Layer FT/SPIDER继续使用其现有实现，未在本次任务中迁移它们的训练配方。
