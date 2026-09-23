# CLIP方法清理归档（2026-09-24）

本轮按[当前13种方法清单](../../docs/CLIP_METHODS.md)清理活动代码。归档保留清理前内容，包括当时已有的未提交修改；不修改VLM方法、数据、原始实验结果、日志或checkpoint。

| 目录/文件 | 内容 |
|---|---|
| `files/alg/` | 已退出的CLIP方法与旧通用算法入口，共15个文件 |
| `files/network/` | 退出的方法使用的视觉Prompt模块，共2个文件 |
| `files/docs/` | 旧FedAG评审和历史参数表，共2个文件 |
| `files/tools/` | 只服务旧日志格式的`log_to_metrics_csv.py`；当前入口直接记录CSV |
| `snapshots/` | 精简前公共模型、工厂、入口、记录工具、测试、脚本和文档的快照 |
| [manifest.json](manifest.json) | 各文件原路径、归档路径、原字节数和SHA-256 |

独立文件移入`files/`；混在公共文件内的旧模型类、旧参数分支和测试随公共文件快照保存在`snapshots/`。当前源码仅保留有效部分。两者不是可直接执行的独立项目，请勿把归档加入`PYTHONPATH`或测试发现路径。

## 恢复与对照

先根据manifest中的`original`与`archived`核对对应关系及SHA-256，再将需要的文件复制到独立目录比较。恢复单个方法还需同步恢复其模型、注册、参数与入口，不能只复制算法文件。恢复共享快照前需合并清理后的修改，避免直接覆盖当前实现。

例如，可只读比较旧公共模型与当前模型：

```bash
diff -u archive/retired_clip_20260924/snapshots/network/models.py network/models.py
```

历史结果保留原文件名、原参数与原协议，不重命名为现有方法，也不自动纳入当前13方法汇总。此前的归档另见[上级索引](../README.md)。
