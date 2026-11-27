# Fed-Beach

用于医学任务的联邦微调实验框架，统一比较 CLIP、SAM 和 VLM 的全参数微调，以及 LoRA、Prompt、Adapter、Selective 四类参数高效微调方法。

每个骨干包含一个全参数基线和12个PEFT方法；每种PEFT范式分别选择一个全局、个性化、泛化方法。各方法均报告 G/P/U/O，方法分组不限制其评价范围。

## 当前实验范围

| 实验 | 骨干 | 数据与客户端 | 指标 |
|---|---|---|---|
| CLIP八分类 | BiomedCLIP ViT-B/16＋PubMedBERT、OpenAI CLIP ViT-B/16 | Fed-ISIC2019，23,170张图像，6个来源/设备客户端 | ACC（当前双头协议） |
| CLIP五分类 | 同上两个骨干 | GDRBench 六域，11,357张图像，固定7:1:2划分，见[GDR说明](docs/GDR_SPLIT.md) | ACC（当前双头协议） |
| SAM二值语义分割 | SAM ViT-B、MedSAM ViT-B | Nuclei_1024，887张图像，7个组织/数据集客户端 | Dice（DSC） |
| VLM医学问答 | LLaVA-Med v1.5-Mistral-7B、LLaVA v1.6-Mistral-7B（NeXT） | SLAKE-EN、VQA-RAD、VQA-Med 2019、PathVQA，57,172条QA，4个来源客户端 | Normalized EM：All/Open/Closed |

固定划分约为7∶1∶2，按客户端留一；每折仅使用可见客户端的训练集与验证集。数据数量、分组限制、跨来源重叠排除和准备方式见 [dataset/README.md](dataset/README.md)。

## 统一实验入口

| Shell入口 | 骨干 | Python训练入口 |
|---|---|---|
| `run_biomedclip_benchmark.sh` | BiomedCLIP | `main_clip.py` |
| `run_openai_clip_benchmark.sh` | OpenAI CLIP | `main_clip.py` |
| `run_sam_benchmark.sh` | SAM ViT-B | `main_sam.py` |
| `run_medsam_benchmark.sh` | MedSAM | `main_sam.py` |
| `run_llava_med_benchmark.sh` | LLaVA-Med | `main_vlm.py` |
| `run_llava_next_benchmark.sh` | LLaVA-NeXT | `main_vlm.py` |

每个Shell入口固定一个骨干，可选择 `all`、`lora`、`prompt`、`adapter`、`selective`、具体方法，以及全部或单个留出折。`full_lora`选择全参数基线与三个LoRA方法。VLM只有一个Python训练入口，由方法注册表选择具体实现。

先预览任务，以下命令不启动训练：

```bash
bash run_biomedclip_benchmark.sh 0 all all --plan_only
bash run_openai_clip_benchmark.sh 1 all all --plan_only
SAM_PLAN_ONLY=1 bash run_sam_benchmark.sh 0 all all
SAM_PLAN_ONLY=1 bash run_medsam_benchmark.sh 1 all all
bash run_llava_med_benchmark.sh 0 all all --plan_only
bash run_llava_next_benchmark.sh 1 all all --plan_only
```

CLIP全参FedAvg使用lr=0.00001；LoRA及默认Adapter使用lr=0.001；默认Prompt使用lr=0.0006；Last-k/FedSPU/SPIDER使用lr=0.00006。上述方法统一AdamW、weight_decay=0.1，每折单档、关闭warmup，累计步数余弦衰减；LoRA最低1e-6，其余上述方法最低0。优化器状态每客户端独立、跨轮保留且不聚合。CLIP其余保留方法和VLM默认搜索0.3×、1×、3×，仅依赖可见validation。SAM按方法配置运行，每骨干默认13方法×7折；任务计划列出训练参数与输出位置。

数据、模型权重及运行环境准备完整后，移除 `--plan_only` 或 `SAM_PLAN_ONLY=1` 即可执行。完整参数见各入口的 `--help` 和 [VLM启动说明](docs/VLM_LAUNCHERS.md)。

## 方法与协议

| 范式 | CLIP | SAM / MedSAM | VLM |
|---|---|---|---|
| LoRA | [统一LoRA框架](docs/CLIP_UNIFIED_LORA.md) | [统一LoRA框架](docs/SAM_UNIFIED_LORA.md) | [全参数与LoRA框架](docs/VLM_UNIFIED_FULL_LORA.md) |
| Prompt | [统一Prompt框架](docs/CLIP_UNIFIED_PROMPT.md) | [统一Prompt框架](docs/SAM_UNIFIED_PROMPT.md) | [统一Prompt框架](docs/VLM_UNIFIED_PROMPT.md) |
| Adapter | [统一Adapter框架](docs/CLIP_UNIFIED_ADAPTER.md) | [统一Adapter框架](docs/SAM_UNIFIED_ADAPTER.md) | [统一Adapter框架](docs/VLM_UNIFIED_ADAPTER.md) |
| Selective | [统一Selective框架](docs/CLIP_UNIFIED_SELECTIVE.md) | [统一Selective框架](docs/SAM_UNIFIED_SELECTIVE.md) | [统一Selective框架](docs/VLM_UNIFIED_SELECTIVE.md) |

CLI名称及完整方法表：[CLIP](docs/CLIP_METHODS.md)、[SAM](docs/SAM_METHODS.md)、[VLM](docs/VLM_METHODS.md)。其中 † / ‡ 表示本文实验中的方法适配，具体改动见对应框架文档。

CLIP默认Prompt组合为PromptFL / PromptFolio / TRIP-CLIP。PromptFolio仅聚合共享提示、保留客户端私有提示，按P_val选模；FedPGP仍可单独运行。实现依据及FedGDR双骨干命令见[PromptFolio](docs/CLIP_PromptFolio.md)。

CLIP默认Adapter组合为CLIP-Adapter（G）/ pFedMMA第5–12层（P）/ FedCLIP（U）。[CLIP-Adapter](docs/CLIP_Adapter.md)训练视觉输出端512→128→512残差MLP，按训练样本数FedAvg，P=G，使用G_val选模。pFedMMA保留双塔内部结构和私有投影，详见[pFedMMA](docs/CLIP_pFedMMA.md)。FedCLIP＋GA、FedMedCLIP保留独立入口。

CLIP默认Selective组合为Selective Layer FT / FedSPU / FedAvg＋SPIDER-CLIP。SPIDER在视觉12层原始参数上执行逐步预训练锚点回退，全部候选按样本数FedAvg，广播后P=G，以G_val选型；CLIP-AST保留显式入口。公式、状态与成本见[SPIDER](docs/CLIP_SPIDER.md)。

SAM/MedSAM 当前统一协议为 `sam_unified_mask0_adamw_cosine_v4`：使用原生第0张掩码、无新增任务头，普通 BCE＋逐图平方分母 soft Dice（系数各1、平滑项1e-5）。全参数和四类 PEFT 均采用 AdamW，初始 lr=1e-4、weight_decay=0.1，按客户端累计优化步数余弦衰减至1e-6，总周期固定为200个本地 epoch，无 warmup 和梯度裁剪。优化器及日程按客户端、分支独立保存，跨轮保留，不参与聚合。

SAM 主实验方法组合为 LoRA：FedAvg＋LoRA / FedSA-LoRA / PEGO；Prompt：FedVPT / Ditto–VPT / TRIP；Adapter：FedAvg–Adapter / Ditto–Adapter / FedSDAF；Selective：FedLastK / FedSPU / FedSPIDER。FedLastK 训练编码器后6个 Block、解码器两个 Block 与完整 neck；FedSDAF 使用编码器192维、解码器64维的私有知识交互，共18,266,112个可训练参数，仅共享 Adapter 参与聚合。FedPGP、Late FT、GPS、FedDG-GA 保留显式对照入口。冻结零训练基线通过 `zero_train` 选择。

VLM 的模型、数据、各范式训练范围与代码导航见 [VLM_AGENT_CONTEXT.md](VLM_AGENT_CONTEXT.md)。

公共约定：

- CLIP和SAM采用非量化FP32，关闭AMP/TF32；VLM采用非量化BF16计算，可训练主参数、累积梯度、优化器状态及敏感归约保持FP32，关闭TF32。
- G评价全局模型在可见客户端测试集上的宏平均；P评价聚合、广播后的客户端模型并保留方法规定的私有状态；U评价全局模型在留出客户端全部数据上的表现；O=(G+P+U)/3。
- G/U方法依据G_val选模，P方法依据P_val选模。测试集与U不参与调参或选模，各能力使用同一最佳检查点。
- 最多200轮，每轮验证，至少50轮；40次验证未超过独立早停参考值加0.001则早停。任意严格验证新高立即保存最佳完整状态，平局保留较早轮；每10轮及结束时保存最新状态。
- 本地通常每轮1个完整epoch；CLIP batch=32，SAM batch=4，VLM micro-batch=2、梯度累积64次。方法特有的损失、聚合、私有参数和优化器生命周期按各自协议保留。
- 结果同时记录最佳轮与实际停止轮、训练参数量、通信量、显存峰值，以及各折G/P/U/O；最终跨留出折取平均。

精度细节见 [数值精度协议](docs/NUMERICAL_PRECISION_PROTOCOL.md)。CLIP的ISIC固定分类与冻结参考文本为 `This is a dermoscopic image of {class_name}.`，GDR为 `This is a fundus photograph showing {class_name}.`；可学习Prompt保留各方法的上下文构造。VLM使用官方 `mistral_instruct` 与统一短答指令，见 [生成协议](docs/VLM_GENERATION_PROTOCOL.md)。

## 环境、数据和模型准备

CLIP/SAM与VLM分别使用匹配的Python/PyTorch环境。CLIP的当前补充依赖位于 `requirements-clip-unified.txt`，需配合已有PyTorch、torchvision及科学计算/数据处理依赖；旧 `requirements.txt` 和 `requirements-clip.txt` 记录历史环境。

VLM固定依赖及环境准备入口为：

```bash
bash tools/vlm/setup_vlm_unified_env.sh
```

该脚本默认使用Python 3.10，在 `.venv-vlm-unified/` 安装 `requirements-vlm-unified.txt`。两种VLM骨干沿用各自固定版本的官方实现，资产准备工具记录代码版本和权重校验值。

数据与模型准备工具：

```bash
python tools/clip/prepare_isic2019_split.py --help
python tools/clip/prepare_clip_unified_models.py --help
python tools/sam/prepare_nuclei_split.py --help
python tools/sam/verify_sam_labels.py --help
.venv-vlm-unified/bin/python tools/vlm/prepare_vlm_data.py --help
.venv-vlm-unified/bin/python tools/vlm/prepare_vlm_unified_assets.py --help
```

数据路径、模型权重路径及Python解释器可通过入口参数或环境变量指定。SAM示例变量为 `SAM_DATA_ROOT`、`SAM_SPLIT_DIR`、`SAM_CHECKPOINT`、`MEDSAM_CHECKPOINT`、`SAM_PYTHON`；CLIP与VLM变量见入口帮助。

CLIP 切换 GDR 使用 `--dataset gdr`（或启动器环境变量 `CLIP_DATASET=gdr`）。先运行 `python tools/clip/prepare_gdr_split.py` 生成固定 v2 清单，再通过两个模型的现有启动脚本运行；当前双头ACC结果默认写入 `result/BiomedCLIP_ACC/`、`result/OpenAI_CLIP_ACC/`，其下第一层为方法名。DEEPDR、RLDR 按患者分组，六域完全重复内容均绑定到同一集合；全部图片及原标签保留，原 v1 划分已停用。该固定 7:1:2 分组规则是项目适配，详见 [划分依据与数量](docs/GDR_SPLIT.md)。

全参、LoRA三方法及默认Prompt/Adapter三方法使用[双分类头1:1＋ACC](docs/CLIP_ACC_CLASSIFIER_HEAD.md)：
服务器初始化并聚合共享Linear，图文类别CE＋Linear CE，保留原生附加目标与私有状态。
Zero-shot只采用原生图文预测与ACC。Last-k(k=4)、FedSPU、SPIDER同样接入共享双头，默认AUC；
统一AdamW lr=6e-5、eps=1e-8、weight_decay=.1，客户端状态跨轮保留、余弦至0、无warmup。
FedSPU仅活动视觉坐标更新，SPIDER仅视觉候选回退；共享头完整训练、聚合和广播。详见[Selective框架](docs/CLIP_UNIFIED_SELECTIVE.md)。

Git 保存实验代码及根目录说明。`论文整/`、`论文整理/`、`写作/`、`dataset/`、`docs/`、`checkpoints/`、`archive/`、`result/`、`tests/` 均由 `.gitignore` 完整排除；原有 `论文写作/` 及本地代理配置的排除规则继续保留。数据、固定划分清单、权重、测试夹具及文中指向这些目录的文档由本地工作区单独保存，运行前需准备相应资产。

## 结果与验证

当前CLIP双头ACC目录见上；ISIC双头ACC另使用 `result/CLIP_ISIC_ACC/` 根目录。
SAM 默认写入 `result/SAM/nuclei_70_10_20/sam_unified_mask0_adamw_cosine_v4/` 下的骨干与方法目录；VLM 写入 `result/VLM/` 的协议、骨干和方法目录；可使用输出路径选项覆盖。
详细汇总命令见 [tools/README.md](tools/README.md)，新CLIP结果汇总需指定 `--eval_metric acc`。

数据隔离、训练/聚合、私有状态和断点恢复测试在本地 `tests/` 中维护，不随仓库发布。已具备本地测试文件的工作区可执行：

```bash
# 在CLIP/SAM环境中
python -m unittest tests.test_isic_split tests.test_nuclei_sam tests.test_sam_main tests.test_clip_unified -q

# 在VLM环境中
.venv-vlm-unified/bin/python -m pytest tests/test_vlm_data_split.py tests/test_vlm_main.py tests/test_vlm_launchers.py -q
```

完整测试还包含依赖本地资产、参考仓库或显式启用CUDA的检查，需准备相应资源。验证记录保存在 [docs/audits/](docs/audits/)；功能测试结果不代表完整数据集实验性能。

## 项目结构

```text
alg/             # CLIP / SAM / VLM联邦训练与聚合
network/         # CLIP / SAM / VLM模型及common组件
datautil/        # clip / sam / vlm / common数据加载与划分
util/            # clip / sam / vlm / common协议、指标与辅助工具
tools/           # clip / sam / vlm / common准备、调度与汇总命令
dataset/         # 数据说明、来源与固定划分元数据
tests/           # 回归、集成与可选资产检查
docs/            # 方法说明、实验协议与验证记录
main_clip.py     # 当前CLIP单次训练入口
main_sam.py      # 当前SAM单次训练入口
main_vlm.py      # 当前VLM单次训练入口
```

各目录的README说明模块分工。仍有实际调用的历史ISIC入口及VLM精度对照辅助保留；历史源码、参考仓库和旧运行快照在本地 `archive/` 与运行目录中保存，不随Git提交。

## 引用与许可

项目基于 [Microsoft PersonalizedFL](https://github.com/microsoft/PersonalizedFL) 扩展。使用相关方法时请引用其原始论文；方法说明中记录论文与参考实现。许可证见 [LICENSE](LICENSE)。
