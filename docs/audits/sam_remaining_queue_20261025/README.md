# SAM剩余实验提交（2026-10-25）

用户授权排队运行两个SAM骨干的零训练基线、FedAvg全参、Prompt/Adapter/Selective各三方法。
已提交到独立tmux后台监督进程，运行目录为
`result/_run/20261025_002038_sam_remaining/`。
代码快照、任务计划、资源调度器、逐任务启动前校验及实时状态保存在该本地目录。

| 类型 | 每骨干方法 | 每骨干折数 |
|---|---|---:|
| 零训练 | zero_train_sam | 7 |
| 全参 | fedavg_sam | 7 |
| Prompt | fedvpt_sam、fedpgp_sam、trip_sam | 21 |
| Adapter | fedavgadapter_sam、ditto_sam、feddgga_sam | 21 |
| Selective | fedavglateft_sam、fedspu_sam、fedavggps_sam | 21 |

两个骨干合计154个折实验。零训练基线每骨干推理一次全体887张图像即可得到七折结果，
故实际队列为140个训练任务＋2个基线任务，共142项。
输出分别位于`result/SAM-B/<方法名>/`和`result/MedSAM/<方法名>/`。

零训练基线固定为原生`multimask_output=False`单掩码：不加外部提示，不拟合任务头，
不选头或根据validation选择模型；G/P对可见test宏平均，U用留出域全部图像。
其输出与微调方法的可训练4→1任务头有所不同，在结果身份中明确标记。

原LoRA队列保留，未重复提交LoRA。两份FedVPT折0从第40轮完整断点续训，
其全部七折使用同一份已验证的原代码快照；其他新方法使用本次固定的新代码快照。
启动前校验142项通过，验证既有VPT代码99个文件及断点指纹、数据和权重SHA256。
不同方法的历史口径分别记录，不将不同协议的折混合为同一方法均值。

队列候选GPU：1、3、4、5、6、7；与原LoRA队列共用GPU和任务互斥锁。
训练要求空闲显存56GiB，基线8GiB，启动时利用率不超过30%，每30秒复查。
磁盘保留64GiB，并预留同时运行任务的完整检查点写入预算；存储或显存不足时继续等待。
控制器由监督进程管理，异常退出可恢复监控及认领仍运行的任务；任务日志、失败和重试状态单独记录。

提交核验时GPU剩余显存约6.4GiB，142项均等待资源、尝试次数0。
后台进程已运行，并非已开始训练；最新情况以本机`queue_status.json`为准。
`submission.json`和`verification.json`记录本次提交快照。

验证：5项基线/入口测试、3项队列资源调度测试、两个真实权重的CPU原生前向均通过。
未将CPU单图检查作为正式成绩。每个训练方法目录在完成一折后生成`method_summary.json`，
只有7折齐全才标记`final=true`；基线独立输出`zero_train_summary.json`。

查看实时状态：

```bash
cat result/_run/20261025_002038_sam_remaining/queue_status.json
tmux -L sam-remaining list-sessions
tail -n 20 result/_run/20261025_002038_sam_remaining/queue.log
```
