# VLM统一实验入口验收（2026-10-24）

当前仅保留两个实验shell入口：`run_llava_med_benchmark.sh`、`run_llava_next_benchmark.sh`。
它们分别固定Med与NeXT骨干，共用`tools/run_vlm_benchmark.py`和内部队列库`util/vlm_queue.py`。
用法见[启动说明](../../VLM_LAUNCHERS.md)。

删除原6个shell与6个分散Python队列；路径和删除前SHA256见[removed_entries.json](removed_entries.json)。
旧套件中的结果解析/GPU采样函数迁移到`util/vlm_legacy_reporting.py`，相应历史精度比较工具仍可导入使用。
各范式Python训练后端、算法实现、参考资料和实验结果保留。

| 检查 | 结果 | 记录 |
|---|---|---|
| 新入口、共享队列、原VLM各范式和历史工具回归 | 239 passed，7 skipped | [regression.txt](regression.txt) |
| 共享CLIP/VLM协议unittest | 10 passed | [shared_protocol.txt](shared_protocol.txt) |
| 初次入口/恢复/汇总检查 | 133 passed | [tests.txt](tests.txt) |
| 真实shell计划：Med | 13方法×4折＝52实验，156候选训练 | [Med计划](llava_med_plan.jsonl) |
| 真实shell计划：NeXT | 13方法×4折＝52实验，156候选训练 | [NeXT计划](llava_next_plan.jsonl) |
| Shell/Python语法及源码引用 | 通过；当前代码/文档无已删除入口引用 | [源码指纹](source_hashes.json) |

跳过的是已有作者参考代码对照测试，其旧参考路径不可用；新入口测试没有跳过。
历史审计、结果快照内的旧路径属于当时记录，未修改。

覆盖：all完整13方法、所有范式/单方法/单折、三档LR及明确单LR选项，
原配方LR/精度/200轮预算/128有效batch/角色选模不变，数据/资产/输出含空格路径，
环境及CLI覆盖、骨干不可切换、非法输入不启动、同骨干排重锁及不同骨干同时持锁，
四范式实际调度及失败停止、删除后源码指纹完整、旧报告解析工具可导入。
计划模式不创建结果目录，不读取模型权重；各候选先训练/validation，再选择一个评价test/U。
汇总写入加短时锁，允许Med/NeXT在不同GPU并行运行。

运行示例：

```bash
bash run_llava_med_benchmark.sh 0 all all --plan_only
bash run_llava_next_benchmark.sh 1 selective all --plan_only
```

本次未启动正式训练，未下载或改动预训练权重。完整计划及路由统计见[plans.json](plans.json)。
