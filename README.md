# Fed-Beach

用于医学任务的联邦微调实验框架，统一比较 CLIP、SAM 和 VLM 的全参数微调，以及 LoRA、Prompt、Adapter、Selective 四类参数高效微调方法。

每个骨干包含一个全参数基线和12个PEFT方法；每种PEFT范式分别选择一个全局、个性化、泛化方法。各方法均报告 G/P/U/O，方法分组不限制其评价范围。

## 当前实验范围

| 实验 | 骨干 | 数据与客户端 | 指标 |
|---|---|---|---|
| CLIP八分类 | BiomedCLIP ViT-B/16＋PubMedBERT、OpenAI CLIP ViT-B/16 | Fed-ISIC2019，23,170张图像，6个来源/设备客户端 | BACC |
| SAM二值语义分割 | SAM ViT-B、MedSAM ViT-B | Nuclei_1024，887张图像，7个组织/数据集客户端 | Dice（DSC） |
| VLM医学问答 | LLaVA-Med v1.5-Mistral-7B、LLaVA v1.6-Mistral-7B（NeXT） | SLAKE-EN、VQA-RAD、VQA-Med 2019、PathVQA，57,173条QA，4个来源客户端 | Normalized EM：All/Open/Closed |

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

CLIP和VLM默认采用0.3×、1×、3×三档学习率搜索，仅依据可见validation选择候选。SAM统一入口按方法配置运行；每个骨干默认13方法×7折。任务计划会列出实际训练参数和输出位置。

数据、模型权重及运行环境准备完整后，移除 `--plan_only` 或 `SAM_PLAN_ONLY=1` 即可执行。完整参数见各入口的 `--help` 和 [VLM启动说明](docs/VLM_LAUNCHERS.md)。

## 方法与协议

| 范式 | CLIP | SAM / MedSAM | VLM |
|---|---|---|---|
| LoRA | [统一LoRA框架](docs/CLIP_UNIFIED_LORA.md) | [统一LoRA框架](docs/SAM_UNIFIED_LORA.md) | [全参数与LoRA框架](docs/VLM_UNIFIED_FULL_LORA.md) |
| Prompt | [统一Prompt框架](docs/CLIP_UNIFIED_PROMPT.md) | [统一Prompt框架](docs/SAM_UNIFIED_PROMPT.md) | [统一Prompt框架](docs/VLM_UNIFIED_PROMPT.md) |
| Adapter | [统一Adapter框架](docs/CLIP_UNIFIED_ADAPTER.md) | [统一Adapter框架](docs/SAM_UNIFIED_ADAPTER.md) | [统一Adapter框架](docs/VLM_UNIFIED_ADAPTER.md) |
| Selective | [统一Selective框架](docs/CLIP_UNIFIED_SELECTIVE.md) | [统一Selective框架](docs/SAM_UNIFIED_SELECTIVE.md) | [统一Selective框架](docs/VLM_UNIFIED_SELECTIVE.md) |

CLI名称及完整方法表：[CLIP](docs/CLIP_METHODS.md)、[SAM](docs/SAM_METHODS.md)、[VLM](docs/VLM_METHODS.md)。其中 † / ‡ 表示本文实验中的方法适配，具体改动见对应框架文档。

公共约定：

- CLIP和SAM采用非量化FP32，关闭AMP/TF32；VLM采用非量化BF16计算，可训练主参数、累积梯度、优化器状态及敏感归约保持FP32，关闭TF32。
- G评价全局模型在可见客户端测试集上的宏平均；P评价聚合、广播后的客户端模型并保留方法规定的私有状态；U评价全局模型在留出客户端全部数据上的表现；O=(G+P+U)/3。
- G/U方法依据G_val选模，P方法依据P_val选模。测试集与U不参与调参或选模，各能力使用同一最佳检查点。
- 最多200轮，每轮验证，至少50轮；40次验证未超过独立早停参考值加0.001则早停。任意严格验证新高立即保存最佳完整状态，平局保留较早轮；每10轮及结束时保存最新状态。
- 本地通常每轮1个完整epoch；CLIP batch=32，SAM batch=4，VLM micro-batch=2、梯度累积64次。方法特有的损失、聚合、私有参数和优化器生命周期按各自协议保留。
- 结果同时记录最佳轮与实际停止轮、训练参数量、通信量、显存峰值，以及各折G/P/U/O；最终跨留出折取平均。

精度细节见 [数值精度协议](docs/NUMERICAL_PRECISION_PROTOCOL.md)。CLIP固定分类与冻结参考文本统一为 `This is a dermoscopic image of {class_name}.`；可学习Prompt保留各方法的上下文构造。VLM使用官方 `mistral_instruct` 与统一短答指令，见 [生成协议](docs/VLM_GENERATION_PROTOCOL.md)。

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

Git保存代码、说明、来源/校验信息、固定划分元数据和选定的结果报告。原始图像/数组、Parquet、压缩包、完整VQA记录、模型权重、运行快照和原始预测由 `.gitignore` 排除。VLM完整问答清单需从本地来源数据准备，不能仅凭仓库中的manifest直接训练。

## 结果与验证

当前入口默认将输出写到 `result/CLIP/`、`result/SAM/`、`result/VLM/` 的相应协议、骨干和方法目录；可使用输出路径选项覆盖。详细汇总命令见 [tools/README.md](tools/README.md)。

数据隔离、训练/聚合、私有状态和断点恢复测试位于 `tests/`。下面是可独立使用小型数据与模型夹具的基础检查：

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
