# VLM单一Python训练入口验收（2026-10-24）

当前Python训练入口仅为`main_vlm.py`，支持全部13种方法与Med/NeXT两个骨干。
原Adapter、Prompt、Selective、FullFT/LoRA四个独立入口已删除，统一参数解析、训练循环、
验证选模、完整恢复及结果写入；各方法通过`util/vlm_registry.py`选择既有模型、训练器和版本化配方。
两个shell和共享队列均调用`main_vlm.py`。

旧主程序中历史工具需要的参数解析、训练/日志/结果函数移至`util/vlm_legacy.py`。
该模块无CLI，不由当前实验入口导入；历史精度比较与结果复核显式使用它。
删除/迁移记录：[previous_entries.json](previous_entries.json)、[consolidation.json](consolidation.json)。

| 验证 | 结果 | 记录 |
|---|---|---|
| 原生统一框架与队列回归 | 228 passed，6 skipped | [initial_tests.txt](initial_tests.txt) |
| 单入口13方法完整小模型流程、历史工具兼容 | 102 passed，2 skipped | [entry_and_legacy_tests.txt](entry_and_legacy_tests.txt) |
| Shell及报告工具 | 16 passed | [shell_and_reporting_tests.txt](shell_and_reporting_tests.txt) |
| 共享CLIP/VLM协议 | 10 passed | [shared_protocol.txt](shared_protocol.txt) |
| Med/NeXT原生小模型CPU集成 | 16 passed，覆盖26个方法/骨干组合 | [native_cpu.txt](native_cpu.txt) |
| 合并前后默认配方对照 | 26组一致 | [defaults_comparison.txt](defaults_comparison.txt) |

前五组共372项通过，8项已有参考代码依赖检查跳过；新入口和原生集成检查均未跳过。
26组默认配方对照在独立记录中再次确认，不重复计入372项。

合并前保存[before_contracts.json](before_contracts.json)，合并后保存[after_contracts.json](after_contracts.json)。
全部26组模型/方法的配方、参考LR、Projector LR、优化器放置、通信预算、micro/accumulation、
早停参数及默认模型/源码/输出路径与合并前一致。源码结构发生变化，因此实现指纹更新；
旧代码检查点不会跳过身份校验而强行恢复。

单入口测试对全部13方法使用小模型与真实方法训练器，执行本地训练、特殊聚合、广播、
G/P验证、严格最佳保存、最后状态和同一best的最终test/U与JSONL。
原生集成使用官方tokenizer/processor及小随机CLIP+Mistral，核验原生图像处理、
参数范围、BF16/FP32、梯度、激活重算和greedy生成；未改变算法内部数值实现。
这些检查不代表完整7B性能或显存结果，本次未启动正式实验。

两份shell的全部计划各52个折实验、156次LR候选，合计312次均指向唯一训练入口：
[queue_routing.json](queue_routing.json)。所有当前源码引用均存在，根目录无其他`main_vlm*.py`文件。
源码指纹见[source_hashes.json](source_hashes.json)，兼容工具指纹见[compatibility_sources.json](compatibility_sources.json)。

```bash
.venv-vlm-unified/bin/python main_vlm.py --help
.venv-vlm-unified/bin/python main_vlm.py --alg fedspu_vlm --backbone llava_med --unseen 0 --data_only
bash run_llava_med_benchmark.sh 0 all all --plan_only
bash run_llava_next_benchmark.sh 1 all all --plan_only
```
