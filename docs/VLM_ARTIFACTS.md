# VLM 实验文件说明

当前 H20 九方法实验和两个 FedSA 对照保存在项目根目录的 `VLM_new/`，运行产物不上传 Git。
`VLM/` 只保留旧版实验结果，不能与当前协议的指标混用。

| 目录或文件 | 用途 |
|---|---|
| `VLM_new/results.md`、`results.csv/json` | 九方法结果汇总，进行中/中断状态不能当作完成结果 |
| `VLM_new/<方法名>/` | 该方法的实际配置、最佳/恢复权重、每轮 loss、EM-ACC、训练日志和效率记录 |
| `VLM_new/fedsalora_precision_comparison/` | 同一断点续训五轮的 BF16/FP32 参数更新对照 |
| `VLM_new/fedsalora_fedavg_recipe_comparison/` | FedSA 采用 FedAvg+LoRA 本地训练配置、从预训练模型重新训练的对照 |
| `VLM_new/diagnostics/` | G/U 退化、平均 B 和更新精度的诊断证据，不是正式性能结果 |
| `VLM_new/preflight/*.json` | 九方法真实单 batch 检查的结构化结果，不是完整训练结果 |
| `VLM_new/provenance/` | 代码/依赖/数据来源、策略变更及清理记录 |

每个运行目录的 `launch.json`、实际 `*_config.json`（或 `config.json`）和状态文件应结合查看。
`*_last.pth` 用于恢复，普通 `.pth` 用于最佳模型评估，两者都保留；即使训练结束于最佳轮，
它们也可能包含不同的恢复和评估元数据。不要仅凭文件大小相近就删除。

两个对照目录中的 `provenance/code/` 是执行中的固定代码版本，启动命令直接引用它。
`baseline/`、`input_checkpoint.pth` 和哈希清单用于保证比较起点一致；这些副本也应保留。

清理仅针对已结束任务的 Python 缓存、失效 PID/空锁文件、被成功预检替代的失败尝试、
有完整结构化结果的预检加载日志，以及过期启动策略的中间备份。清理前必须确认相关进程已退出。
正式训练日志、所有权重、CSV/JSON 结果、loss 图和诊断参考文件保留。

2026-10-09 共删除 161 个冗余文件（3,479,228 字节），保留全部 9 个 `.pth` 文件，
并核对其余 348 个文件在删除操作前后的大小及修改时间一致。
逐文件路径、SHA256 和删除原因见本机 `VLM_new/provenance/cleanup_20261009.json`。
Git 中移除的是旧 `VLM/logs/` 的 90 个 Slurm 日志；历史结果可继续查阅。
