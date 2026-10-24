# SAM-B 正式实验

Nuclei_1024 七域留一，seed=0；仅原版 SAM ViT-B，三个 LoRA 方法各七折，共21个任务。
结果分别位于 `fedavglora_sam/`、`fedsalora_sam/`、`fedpego_sam/`。

统一配置：独立Q/V，rank预算16，FP32关闭AMP/TF32，batch4，Adam lr=1e-4，
客户端状态跨轮保留；最多200轮，每轮验证，最少50轮，patience40。
FedAvg+LoRA、PEGO按G_val选模，FedSA按P_val选模；同轮记录G/P/U/O。

GPU 1、3各维护串行队列。任务顺序和分配见 `_run/20261022_222117/plan.json`；
队列日志见 `_run/20261022_222117/queue.log`，各折日志保存在对应方法的 `logs/`。
本次代码快照、环境与校验值见 `_run/20261022_222117/launch_manifest.json`。
后续排队任务从该代码快照启动。全部任务成功完成后生成本目录的 `results.md`。

## 新增 Prompt 七折实验

FedAvg+VPT、FedPGP、TRIP各7折，共21个新增任务，分别保存到
`fedvpt_sam/`、`fedpgp_sam/`、`trip_sam/`。
采用原版SAM ViT-B权重和SAM mean/std归一化；与既有LoRA使用相同公共实验协议。
FedAvg+VPT/TRIP按G_val选模，FedPGP按P_val选模。

新增任务与MedSAM的42个LoRA/Prompt任务共用GPU 4、5、6、7队列，每卡单任务。
既有LoRA队列继续使用GPU 1、3。
本模型新增任务计划和启动配置位于 `_run/20261023_014448_lora_prompt/`；
该目录中的 `queue_status.json`、`queue.log` 和 `code/` 链接到这次联合提交的记录。
全部新增任务结束后生成 `results_lora_prompt.md`。
