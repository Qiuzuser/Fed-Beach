# FedAvg+LoRA / FedSA-LoRA 优先调度（2026-10-26）

用户要求优先运行SAM实验中的FedAvg+LoRA和FedSA-LoRA。
两个骨干合计28折，SAM-B FedAvg+LoRA折0此前已完成，剩余27折获得最高优先级。
先续训已有完整断点，再安排未开始的折。任务命令、batch4、FP32、学习率、
数据划分、权重、输出目录及冻结训练代码快照均未改变。

已调整现有LoRA队列`result/_run/20261024_012906_sam_lora_resume/`：

1. SAM-B FedAvg+LoRA，留出食管，从第120轮恢复。
2. MedSAM FedSA-LoRA，留出肾上腺，从第30轮恢复。
3. MedSAM FedAvg+LoRA，留出肾上腺，从第40轮恢复。
4. SAM-B FedAvg+LoRA，留出胆管，从第10轮恢复。

随后优先完成两方法其余折。PEGO待上述两方法全部完成后运行。
另一剩余实验队列进入`waiting_priority`，保留138项待跑任务；自动读取优先队列状态，
所有优先折完成后恢复调度，不需用户再次提交。

实测batch4客户端训练峰值约29.2GiB，两种优先方法启动门槛从56GiB改为36GiB，
留出约6.8GiB余量；其他训练方法仍为56GiB。启动时GPU利用率上限仍为30%。
GPU与任务互斥锁继续生效，不停止其他应用的GPU进程。
若该次训练因CUDA OOM退出，保留断点并重新排队，后续门槛提高至56GiB，
同一任务最多3次尝试；只读取当前尝试日志，避免历史OOM误判其他故障。

2026-10-26 22:57启动确认：GPU1运行SAM-B FedAvg+LoRA折1，GPU3运行MedSAM FedSA-LoRA折0。
两个训练日志均确认正确恢复轮次、FP32、batch4和持久Adam配置；GPU进程已实际执行。
原控制器在无训练子进程时正常退出后重启，未中断任何正在运行的实验。

调度策略实现：`tools/sam/queue_priority.py`；四项测试覆盖优先任务完成后的自动交接、
跨队列等待、两方法独立显存门槛和OOM日志隔离。测试通过。
完整旧控制器/计划/状态备份及新激活记录在
`result/_run/20261026_225213_sam_lora_priority/`；本目录保留激活与运行验证摘要。
