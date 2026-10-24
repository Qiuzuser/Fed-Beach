# VLM FedDG-GA Adapter 实现与清理审计（2026-10-24）

已实现 `feddgga_vlm`，按作者发布的 accuracy 分支更新下一轮聚合权重。
使用同一源 validation 的本地/广播后全局 All Normalized EM，初始等权，默认步长0.2；
Adapter与完整Projector共用动态权重，广播后 P=G，test/U不进入反馈或选模。
论文公式与发布代码差异、成本口径、运行命令见[方法说明](../../VLM_FEDDG_GA_ADAPTER.md)。

## 验证结果

| 检查 | 结果与记录 |
|---|---|
| VLM 全套及启动器回归 | 207 passed / 22 skipped，[日志](regression.txt) |
| 补充官方 Med 源码路径后的 legacy 原生集成 | 17 passed，[日志](legacy_native.txt)；覆盖上行清理涉及的模型封装，包含原先22项跳过中的17项 |
| CLIP/VLM 共享协议及旧配置指纹兼容 | 11 passed，[日志](shared_protocol.txt) |
| 最终 GA、统一框架、成本汇总及启动器检查 | 52 passed，[日志](final_checks.txt)；与回归集部分重合，不累加为独立测试数 |
| 小型原生 Med / NeXT，CUDA BF16 | 两者通过；[Med](llava_med_cuda.json)、[NeXT](llava_next_cuda.json) |
| 四折正式数据清单 | 已核验源端排重后的 train/validation 和目标全部QA，[记录](data_folds.json) |
| 队列 | 三种Adapter×两骨干×四折=24个组合，三档LR共72次候选训练；GA单方法24次 |

剩余5个可选参考对照测试因其旧参考路径不存在跳过，分别涉及旧LoRA、PEGO、PromptFL、FedPGP、TRIP；
本次GA和LLM-Adapters参考仓库均存在，公式/结构对照测试实际执行。
共享协议测试通过 `.venv-clip-unified/bin/python -m unittest tests.test_benchmark_protocol` 运行，
因为该环境提供 open_clip，而 VLM 环境没有该依赖；未修改两个环境的依赖。

主测试环境是 Python3.10 / Torch2.6+cu124 / Transformers4.36.2。
CUDA使用物理GPU2，原生模型为小尺寸随机CLIP/Mistral，使用固定官方Tokenizer和图像处理器。
测试确认训练路径、激活重计算梯度一致、冻结参数不变、FP32主参数与Adam状态、Adapter/Projector梯度、
G=P及greedy与原生生成一致。Med视觉token数576；NeXT测试图像为876/1584。
原生CUDA探测使用合成GA分数检验状态机；逐题评分反馈、源validation隔离、非零动态权重断点恢复另由端到端单测验证。

`checkpoints/VLM` 下两个7B模型和CLIP视觉塔的固定资产清单目前均为 `complete=false`，未含完整权重分片。
本次**未启动完整7B训练**，不提供真实任务G/P/U、显存或收敛轮数结论。
上面的随机小模型显存只用于实现检查，不代表7B部署显存。

## 代码、清理与记录

- [协议快照](protocol.json)、[实现文件SHA256](implementation.json)、[环境及权重状态](environment.json)。
- [清理清单](removed_methods.json)：移除FedDAT、C2A、FedSDAF共15个专用源码/测试/说明文件。
  同时删除模型分支、注册项、CLI参数、shell配置、旧队列条目及失效文档链接。
- 当前Adapter仅 `fedavgadapter_vlm`、`ditto_vlm`、`feddgga_vlm`。
  非Adapter历史默认指纹字段仅保留于兼容函数，不提供旧方法入口。
- 历史训练产物、参考论文和作者仓库保留。此次修改未启动或停止已有训练进程。

检查点同时保存全局参数、客户端优化器/步数/RNG和GA反馈历史；只允许完整聚合、广播、验证、权重更新后的轮末恢复。
通信额外计入48 bytes/正式轮的GA分数，逐轮和搜索汇总分别记录额外验证QA与耗时。
