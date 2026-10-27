# MedSAM 正式实验

2026-10-27 22:07起，本项目的SAM-B和MedSAM队列仅调度GPU 0、1、2；GPU 3至7不再分配本项目任务。
已有训练进程保留并由重启后的调度器接管；GPU 2显存不足时自动等待。配置变更与验证记录见
`../../docs/audits/sam_gpu_allocation_20261027/README.md`。

2026-10-26调度更新：SAM-B和MedSAM的FedAvg+LoRA、FedSA-LoRA优先完成；
先续训已有断点，再运行其余折。两方法的启动显存门槛按约29.2GiB实测峰值设为36GiB，
保持batch4、FP32和原优化配置；若发生OOM，该任务后续重试恢复56GiB门槛。
PEGO及本页其他方法保留在队列中，待上述两方法完成后自动接续。
优先级状态：`../_run/20261024_012906_sam_lora_resume/queue_status.json`。

当前采用Nuclei_1024七域固定清单，seed=0；每方法报告七折G/P/U/O。
本次2026-10-25提交零训练基线、全参数FedAvg及Prompt/Adapter/Selective各3种方法，共77个折实验。
三种LoRA继续由原LoRA队列处理，没有重复提交。

| 方法目录 | 方法 | 选模指标 | 折数 |
|---|---|---|---:|
| zero_train_sam | 零训练原生单掩码基线 | 无选模 | 7 |
| fedavg_sam | FedAvg 全参数微调 | G_val | 7 |
| fedvpt_sam | FedAvg+VPT | G_val | 7 |
| fedpgp_sam | FedPGP | P_val | 7 |
| trip_sam | TRIP | G_val | 7 |
| fedavgadapter_sam | FedAvg–AdapterSAM | G_val | 7 |
| ditto_sam | Ditto–AdapterSAM | P_val | 7 |
| feddgga_sam | FedDG-GA–AdapterSAM | G_val | 7 |
| fedavglateft_sam | FedAvg+Late FT | G_val | 7 |
| fedspu_sam | FedSPU | P_val | 7 |
| fedavggps_sam | FedAvg+GPS | G_val | 7 |

训练使用FP32，关闭AMP/TF32；batch4，每个客户端每轮1 epoch；Ditto两分支各1 epoch。
最多200轮，每轮广播后验证，最少50轮、patience40；min_delta=.001仅控制早停计数。
零训练基线冻结原始模型，不加外部提示、不拟合任务头，使用预训练single-mask输出；
每幅图只推理一次，按原固定划分计算七折，训练轮数/参数/通信均为0。

本次两个骨干合计142个执行任务：140个训练任务＋2个基线推理任务，覆盖154个折实验。
队列使用GPU 0、1、2，与原LoRA队列共享互斥锁；每卡同一时刻至多一个本项目任务。
训练要求空闲显存至少56GiB，基线至少8GiB，启动时GPU利用率不超过30%；每30秒复查。
磁盘保留64GiB并预留活动任务的完整检查点写入空间；资源不满足时保持排队。

FedVPT折0从已有第40轮完整断点续训；全部FedVPT折使用原固定代码，保持协议一致。
其他新方法使用2026-10-24核查后的框架。代码快照、权重和清单校验值均在启动前验证。
不同方法/历史版本的训练及通信口径按各自experiment_plan.json记录，不把不同版本的折混成同一方法均值。

队列计划：`../_run/20261025_002038_sam_remaining/queue_plan.json`。
实时状态：`../_run/20261025_002038_sam_remaining/queue_status.json`；日志：同目录`queue.log`。
原LoRA队列：`../_run/20261024_012906_sam_lora_resume/queue_status.json`。

每个方法目录包含experiment_plan.json、logs/及逐折结果和检查点。
训练完成一折后更新method_summary.json，只有七折完成才标记final=true；
基线输出zero_train_summary.json、七折result.json及逐图Dice明细。
运行目录与检查点仅保留在本机，不上传GitHub。此前提交计划已备份在本次运行目录previous_plans/。
