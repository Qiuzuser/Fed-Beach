# 当前 SAM / MedSAM 方法矩阵

SAM ViT-B 与 MedSAM ViT-B 分别运行同一方法矩阵。任务为Nuclei_1024细胞核二值语义分割，
七域留一，每个方法和骨干各7折。†表示按本项目统一框架进行的联邦/骨干/任务适配。

| 范式 | G：全局 | P：个性化 | U：未见客户端泛化 |
|---|---|---|---|
| LoRA | FedAvg+LoRA–SAM† (`fedavglora_sam`) | FedSA-LoRA–SAM† (`fedsalora_sam`) | FedAvg+PEGO–SAM† (`fedpego_sam`) |
| Prompt | FedAvg+VPT–SAM† (`fedvpt_sam`) | FedPGP–SAM† (`fedpgp_sam`) | TRIP–SAM† (`trip_sam`) |
| Adapter | FedAvg–AdapterSAM† (`fedavgadapter_sam`) | Ditto–AdapterSAM† (`ditto_sam`) | FedDG-GA–AdapterSAM† (`feddgga_sam`) |
| Selective | FedAvg＋Late FT–SAM† (`fedavglateft_sam`) | FedSPU–SAM† (`fedspu_sam`) | FedAvg+GPS–SAM† (`fedavggps_sam`) |

另有FedAvg全参数微调基线 `fedavg_sam`，当前方法注册表共13项。
额外零训练测试基线通过两入口的`zero_train`运行：冻结预训练模型、零外部提示，
直接使用原生`multimask_output=False`的单掩码输出，不训练或选择任务头。
一次推理887张图像，按固定清单计算七折；不属于13个训练方法，默认`all`仍只选择训练方法。
G/P/U列表示方法的实验角色；每个方法都报告G、P、U、O。
G/U方法按可见validation的G_val选模，P方法按P_val选模；U数据不参与训练或选择。
结果明确标注SAM-B或MedSAM骨干，分别汇总。

统一为两个入口：[run_sam_benchmark.sh](../run_sam_benchmark.sh)固定SAM ViT-B，
[run_medsam_benchmark.sh](../run_medsam_benchmark.sh)固定MedSAM ViT-B。
二者共用[任务配置与调度](../tools/sam/run_sam_benchmark.sh)，接口均为
`bash 脚本 [GPU_IDS] [all|范式|方法名] [all|0..6]`。

| 方法选择（第二参数） | 内容 | 每骨干七折任务数 |
|---|---|---|
| `all` | 全参数基线＋四类PEFT | 91 |
| `zero_train` | 零训练原生单掩码测试基线 | 1个执行任务，产出7折结果 |
| `full_lora` | 全参数基线＋三种LoRA | 28 |
| `lora` | [LoRA三方法](SAM_UNIFIED_LORA.md) | 21 |
| `prompt` | [Prompt三方法](SAM_UNIFIED_PROMPT.md) | 21 |
| `adapter` | [Adapter三方法](SAM_UNIFIED_ADAPTER.md) | 21 |
| `selective` | [Selective三方法](SAM_UNIFIED_SELECTIVE.md) | 21 |
| 单个方法名，如`ditto_sam` | 指定方法 | 7 |

```bash
# 只打印计划；每条91项
SAM_PLAN_ONLY=1 bash run_sam_benchmark.sh 0,1 all all
SAM_PLAN_ONLY=1 bash run_medsam_benchmark.sh 2,3 all all
# 零训练基线（一次完成所有七折）
SAM_PLAN_ONLY=1 bash run_sam_benchmark.sh 0 zero_train all
SAM_PLAN_ONLY=1 bash run_medsam_benchmark.sh 1 zero_train all
# 正式运行Adapter，分别使用两组GPU
bash run_sam_benchmark.sh 0,1 adapter all
bash run_medsam_benchmark.sh 2,3 adapter all
# MedSAM Ditto只运行留出客户端6的一个实验
bash run_medsam_benchmark.sh 2 ditto_sam 6
```

默认Nuclei七域、unified配方、batch4、200轮上限、每轮验证、最低50轮、patience40，
并启用兼容断点恢复。`SAM_PLAN_ONLY=1`只打印JSONL命令计划，不建结果目录、不启动训练。
统一入口拒绝超过200轮的预算。源码SHA256及通信口径写入实验身份；不兼容的旧目录
不会被覆盖，另设`SAM_SAVE_DIR`保存新实验。七折未齐的汇总明确标注为阶段统计。
骨干由入口固定，旧`SAM_BACKBONES`环境变量不再切换骨干。
原按范式/单方法及`run_nuclei_benchmark.sh`启动脚本已合并，由第二参数选择对应任务。

两入口共用`SAM_PYTHON`、`SAM_DATA_ROOT`、`SAM_SPLIT_DIR`、`SAM_SAVE_DIR`、`SAM_SEED`；
SAM权重用`SAM_CHECKPOINT`，MedSAM权重用`MEDSAM_CHECKPOINT`。可用`SAM_DITTO_LAMBDA`设置Ditto系数。
默认结果根为`result/SAM/nuclei_70_10_20/sam_unified_v1/`，其下分别为
`sam/<方法>/`和`medsam/<方法>/`，各骨干汇总写入自身的`results.md`。
自定义`SAM_SAVE_DIR`仍保留骨干子目录；历史兼容选项`SAM_FLAT_OUTPUT=1`需为两个入口分别指定不同输出根目录。
每张GPU一个串行队列；运行前仅校验当前入口骨干的权重及数据清单。

已退出当前Selective矩阵的方法不进入默认实验计划或当前结果汇总；历史实现和产物单独保留用于溯源。

两入口的Adapter计划各21项、合计42项；Ditto详见[SAM_Ditto_Adapter.md](SAM_Ditto_Adapter.md)。

零训练基线实现位于`tools/sam/evaluate_zero_train.py`，输出到`zero_train_sam/`。
结果包含七折G/P/U/O、逐图Dice和`zero_train_summary.json`；训练轮数、可训练参数和通信量为0，
显存记录评估峰值。G/P使用可见客户端test宏平均，U使用留出域全部图像，P=G；validation仅诊断。
该基线使用预训练原生单掩码输出，而微调方法训练4→1任务头，两者的输出定义在结果身份中明确记录。
