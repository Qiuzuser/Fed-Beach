# 当前CLIP方法清单

双骨干统一入口`main_clip.py`已支持FedAvg全参数及LoRA、Prompt、Adapter、Selective各三种方法，详见[全参/LoRA](CLIP_UNIFIED_LORA.md)、[Prompt](CLIP_UNIFIED_PROMPT.md)、[Adapter](CLIP_UNIFIED_ADAPTER.md)和[Selective](CLIP_UNIFIED_SELECTIVE.md)。Selective统一为视觉12个Block、FP32、每客户端每轮重建AdamW。当前任务为Fed-ISIC2019六客户端皮肤镜八分类。


当前仅支持13种方法：FedAvg全参数基线，加四类微调范式各三种方法。统一框架的清单定义在[util/clip/protocol.py](../util/clip/protocol.py)，两个模型入口共用它。

| 微调范式 | Global | P | U |
|---|---|---|---|
| LoRA | FedLoRA (`fedavglora`) | FedSA-LoRA (`fedsalora`) | FedAvg + PEGO-CLIP† (`fedpego`) |
| Prompt | PromptFL (`promptfl`) | FedPGP (`fedpgp`) | TRIP-CLIP (`tripclip`) |
| Adapter | FedCLIP (`fedclip`) | FedMedCLIP (`fedmedclip`) | FedCLIP＋GA† (`fedclipga`) |
| Selective | Selective Layer FT† (`lastkblocks`) | FedSPU† (`fedspu`) | FedAvg + CLIP-AST† (`clipast`) |

全参数基线为`fedavg`，更新图像编码器与文本编码器整模型。FEGO按所参考论文与仓库的正式名称写作PEGO；对应同一个`fedpego`实现，没有增加第14种方法。

†为自行实现的联邦适配组合。列名是本benchmark的方法分组，每种方法仍报告全部G/P/U/O；U列不意味着原论文都是原生联邦域泛化算法。当前统一CLIP-AST仅选择视觉原参数，文本冻结；历史双塔AST保留于旧入口。

## 入口与设置

统一为两个模型入口：[run_biomedclip_benchmark.sh](../run_biomedclip_benchmark.sh)固定BiomedCLIP，
[run_openai_clip_benchmark.sh](../run_openai_clip_benchmark.sh)固定OpenAI CLIP ViT-B/16。
二者共用[参数入口](../tools/clip/run_clip_benchmark.sh)和[任务配置与队列](../tools/clip/run_clip_unified.py)，
接口均为`bash 脚本 [GPU_IDS] [all|范式|方法名] [all|0..5] [额外选项]`。

| 第二参数 | 内容 | 每骨干折实验数 | 三档LR训练次数 |
|---|---|---:|---:|
| `all`（默认） | 全参数基线＋四类PEFT | 78 | 234 |
| `full_lora` | 全参数基线＋三种LoRA | 24 | 72 |
| `lora` / `prompt` / `adapter` / `selective` | 对应范式的三种方法 | 18 | 54 |
| 单个方法名，如`fedspu` | 指定方法 | 6 | 18 |

第三参数指定某一折时，只运行该留出客户端的任务。学习率搜索默认为参考LR的0.3×、1×、3×；
仅依据当前折可见validation选型，G/U方法用G_val，P方法用P_val。额外选项`--single_lr`只运行参考LR，属于明确指定的预算变体。

```bash
# 只打印计划，各78项实验/234次训练，不创建结果目录、不启动训练
CLIP_PLAN_ONLY=1 bash run_biomedclip_benchmark.sh 0,1 all all
CLIP_PLAN_ONLY=1 bash run_openai_clip_benchmark.sh 2,3 all all
# 正式运行一个范式，分别使用两组GPU
bash run_biomedclip_benchmark.sh 0,1 adapter all
bash run_openai_clip_benchmark.sh 2,3 adapter all
# 单方法单折，指定seed；仍进行三档LR搜索
bash run_openai_clip_benchmark.sh 2 fedspu 5 --seed 7
```

两个入口默认读取`.venv-clip-unified/bin/python`；共享`CLIP_UNIFIED_PYTHON`、`CLIP_UNIFIED_DATA_ROOT`、
`CLIP_UNIFIED_ASSETS`和`CLIP_UNIFIED_SAVE_DIR`配置。默认结果为`result/CLIP/<骨干>/<方法>/unseenN_seedS/`。
骨干由脚本固定，旧`CLIP_BACKBONES`环境变量不再切换它；传`--backbones`会报错，应改用另一入口。
支持`--seed`、`--single_lr`、`--min_free_mib`及路径覆盖选项，详见`--help`。
每张GPU一个串行队列，完整兼容checkpoint自动恢复；代码快照及队列状态位于`result/CLIP/_run/`的独立目录。

原按范式和单方法的五个脚本已合并。旧`run_isic_benchmark.sh`移至
[tools/clip/run_isic_legacy_benchmark.sh](../tools/clip/run_isic_legacy_benchmark.sh)，仅用于历史配方复核，
`tools/clip/run_clip_suite.py`也仍属于该历史配方；当前正式实验使用上述两个模型入口。

统一训练、选模与效率口径见各范式框架；方法依据见对应文档：

- LoRA：[当前统一框架与运行](CLIP_UNIFIED_LORA.md)、[FedLoRA历史依据](CLIP_FedAvg_LoRA.md)、[FedSA-LoRA历史依据](CLIP_FedSA_LoRA.md)、[PEGO历史依据](CLIP_FedAvg_PEGO.md)。双骨干各72个Q/K/V目标，单组rank16或PEGO四组rank4；用第二参数`lora`选择这三个方法。
- Prompt：[PromptFL](CLIP_PromptFL.md)、[TRIP](CLIP_TRIP.md)；FedPGP说明见实验协议。
- Adapter：[统一框架与GA实现](CLIP_UNIFIED_ADAPTER.md)、[FedMedCLIP历史复现依据](CLIP_FedMedCLIP.md)。仅保留FedCLIP、FedMedCLIP、FedCLIP＋GA†；原CLIP-Adapter代码移出活动入口，源码归档于`archive/retired_clip_adapter_20261023/`。
- Selective：[当前统一框架与运行](CLIP_UNIFIED_SELECTIVE.md)、[Layer FT历史依据](CLIP_Selective_Layer_FT.md)、[FedSPU](CLIP_FedSPU.md)、[AST历史依据](CLIP_FedAvg_AST.md)。只保留这三个；FedSelect代码和原配方归档于`archive/retired_clip_fedselect_20261023/`。

## 退出的方法

旧CLIP Zero-shot、FFA-LoRA、FedOTP、FedAPT、FACMIC、FAA-CLIP、LP++、BitFit、Surgical FT、FedTPG，以及旧通用联邦入口已从活动代码移出。取消`extended`队列、`fedavglora_r16`和FedMedCLIP额外别名/消融入口。

保留算法的结构参数仍可通过Python入口显式覆盖，例如`fedavglora --lora_r 16`；额外实验使用独立输出目录，不自动加入主表。原始结果和权重不被删除，也不会自动转换成当前协议的结果。

文件快照、校验值和恢复说明见[清理归档](../archive/retired_clip_20260924/README.md)。
