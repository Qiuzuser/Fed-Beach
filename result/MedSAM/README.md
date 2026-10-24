# MedSAM LoRA / Prompt 正式实验

Nuclei_1024 七域留一，固定 70/10/20 清单、seed=0；每个方法运行7折。
FP32，关闭 AMP/TF32；batch=4，每个可见客户端每轮完整训练1 epoch；
Adam lr=1e-4，客户端优化器状态跨轮保留；最多200轮、最少50轮，
每轮聚合和广播后验证，patience=40、min_delta=0.001只控制早停计数。
G/U方法使用G_val，P方法使用P_val选模，同一最佳checkpoint报告G/P/U/O。
每个方法目录保存七折训练日志、最佳/最新checkpoint和最终结果。

医学骨干使用 `medsam_vit_b.pth`，图像逐图min-max归一化。

| 方法目录 | 方法 | 选模指标 | 折数 |
|---|---|---|---:|
| fedavglora_sam | FedAvg+LoRA | G_val | 7 |
| fedsalora_sam | FedSA-LoRA | P_val | 7 |
| fedpego_sam | FedAvg+PEGO | G_val | 7 |
| fedvpt_sam | FedAvg+VPT | G_val | 7 |
| fedpgp_sam | FedPGP | P_val | 7 |
| trip_sam | TRIP | G_val | 7 |

本目录共42个正式任务，与SAM-B的21个Prompt任务共用GPU 4、5、6、7队列，
每张GPU同一时刻运行一个本队列任务；开跑前检查可用显存至少56GiB、当前利用率不超过30%。
不同方法按折交错排队，空闲工作进程领取下一个任务。

- 本模型任务计划：`_run/20261023_014448_lora_prompt/plan.json`
- 启动配置、代码快照校验值：`_run/20261023_014448_lora_prompt/launch_manifest.json`
- 全部63个任务的动态状态：`_run/20261023_014448_lora_prompt/queue_status.json`
- 队列日志：`_run/20261023_014448_lora_prompt/queue.log`
- 各折日志：`<方法目录>/logs/<方法>_unseen<折号>_seed0.log`

队列使用独立代码快照，后续修改工作区不会改变已提交任务。
完成后生成 `results_lora_prompt.md`；失败任务在队列状态中单独标记。
