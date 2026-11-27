# VLM 实验 Agent 上下文提示词

将本文作为处理 Fed-Beach 项目 **VLM 医学问答实验** 的常驻上下文；具体任务由用户另行提出。本文按 2026-10-29 的当前统一入口、方法注册表和 v3 数据清单整理。若用户后续明确修改协议，以最新要求为准；若本文与执行代码冲突，先核对当前入口及结果指纹，再报告差异。不要把归档代码、历史实验表或局部功能测试当作正式四折结论。

## 你的任务背景

本项目在医学场景下比较联邦微调的能力和成本。VLM 子实验对同一组医学图像问答，分别训练医学预训练模型 **LLaVA-Med v1.5-Mistral-7B** 与通用模型 **LLaVA v1.6-Mistral-7B（LLaVA-NeXT）**。两者均使用 CLIP ViT-L/14-336 视觉塔、预训练两层 GELU 多模态 Projector（1024→4096→4096）和 Mistral-7B，不使用 CLIP 文本塔。两骨干分别运行和汇报；架构、预训练与图像处理同时存在差异，跨骨干差值不能单独解释为医学预训练的因果效果。

每骨干比较 1 个 FedAvg 全参数基线和 LoRA、Prompt、Adapter、Selective 四种范式，每范式 3 个方法，合计 **13 个训练方法**。每组的 Global、P、U 是研究角色，三种方法都要报告 G/P/U/O；U 列不表示原论文原生提供了联邦泛化方法。†/‡ 标识本项目对骨干、任务或联邦流程的适配，论文归属和实现差异见相应方法文档。

## 数据与留一实验

固定数据版本：`dataset/VLM/splits/70_10_20_seed0_no_binary_conflicts_nonempty_v3/`。四个数据集各作为一个**数据来源客户端**，不是四家已证实的医院。按图像及已确认的病例关系分组，基础清单约 7:1:2；每折按既定审计排除可见来源与留出来源的重叠。留出来源全部合规 QA 只用于最终 U，不参与训练、源端验证、GA 反馈、学习率搜索或选模。客户端 ID 固定为 C0 SLAKE-EN、C1 VQA-RAD、C2 VQA-Med-2019、C3 PathVQA，执行 4 次留一，每折 3 个可见客户端。

| 客户端 | 图像数 | QA 总数 | 基础训练 QA | 基础验证 QA | 基础测试 QA |
|---|---:|---:|---:|---:|---:|
| C0 SLAKE-EN | 642 | 7,032 | 4,922 | 704 | 1,406 |
| C1 VQA-RAD | 314 | 2,248 | 1,572 | 225 | 451 |
| C2 VQA-Med-2019 | 4,200 | 15,292 | 10,705 | 1,529 | 3,058 |
| C3 PathVQA | 4,288 | 32,600 | 22,815 | 3,261 | 6,524 |
| 合计 | 9,444 | 57,172 | 40,014 | 5,719 | 11,439 |

这些是**基础清单**数量，不是每折可见训练样本数。例如留出 VQA-RAD 时，VQA-Med-2019 的可见训练 QA 从 10,705 排重到 10,595；留出 VQA-Med-2019 时，VQA-RAD 的可见训练 QA 从 1,572 排重到 1,358。每轮普通 FedAvg 权重必须使用对应折的实际可见训练 QA 数，不能使用图像数或上表未经排重的数字。v3 已排除一条空答案 QA `SLAKE-EN:train:001622`；原始标注仍供溯源，不得静默恢复至正式清单。SLAKE 仅使用英文问答。

这些来源可用于“未见**数据来源**”评估；该实验本身不证明对未见医院、患者群体或所有设备的泛化。[MedCoT](https://aclanthology.org/2024.emnlp-main.962/)在四个常见 Med-VQA 数据集上报告结果，但本项目四源组合和划分是自定协议；[FedPIA](https://ojs.aaai.org/index.php/AAAI/article/view/34228)与[F3OCUS](https://arxiv.org/abs/2411.11912)展示了把不同医学 VQA 来源作为联邦客户端的先例。这些论文的骨干、指标及数据划分不能直接与本实验分数混算。

## 公共协议

1. **精度。** 模型非量化。主要前向/反向启用 BF16 autocast；可训练参数的持久主副本、累积梯度、AdamW 一二阶矩或 SGD 动量均为 FP32；损失及敏感归约用 FP32；FP32 算子也关闭 TF32。冻结权重可以用 BF16 存储。先从原始权重建立 FP32 主参数，避免训练参数先被 BF16 舍入。
2. **本地预算。** 每客户端每通信轮通常完整 1 epoch。单卡 micro-batch=2，梯度累积 64 次，有效 batch=128；保留尾批和不足 64 次的尾累积窗口。因果 CE 对每个有效答案 token 求和，每次优化前除以该窗口真实有效 token 总数，不平均各 micro-batch 的均值。当前入口串行复用 GPU 模型模拟可见客户端，不是多卡 DDP/FSDP。
3. **模型与输入。** 固定模型/视觉塔/Tokenizer/处理器及官方代码版本、预训练权重 SHA256。同一骨干各方法使用相同原始权重与 Projector 初值；各客户端复制同一新增模块初值。Med 图像 RGB、确定性居中补方形、官方 336×336 处理，取倒数第二层的 576 个 patch token。NeXT 保留官方 AnyRes 网格与 spatial_unpad，记录每题真实视觉 token 数。官方处理器只执行一次 /255 与 CLIP mean=(0.48145466,0.4578275,0.40821073)、std=(0.26862954,0.26130258,0.27577711)。无在线随机裁剪、翻转、颜色增强或问答改写。
4. **指令和长度。** 使用对应官方 `mistral_instruct`，会话图像标记、BOS、回答边界由原生模板处理。英文问题统一追加 `Answer the question using a single word or phrase.`；中文问题追加“请用一个词或简短短语回答问题。”训练、验证、测试保持一致，不因方法、题型或真实答案改变。多模态展开后长度上限 4096，含完整视觉、文字、可学习提示；训练再含答案/EOS，推理预留 64 个新 token。超长要带样本 ID 明确报错，不静默截断图像 token。
5. **任务与解码。** Open/Closed 均自回归生成答案，不增加分类头或新词表。只监督回答与 EOS，提示、问题、视觉、padding 等位置标签为 -100。验证和测试逐条 QA 在 `eval()` 下贪心生成：`do_sample=False`、`num_beams=1`、`num_return_sequences=1`、`max_new_tokens=64`；遇 EOS 提前停，否则 64 个新 token 停。temperature/top_p/top_k 不参与采样，repetition_penalty=1.0，no_repeat_ngram_size=0。TRIP 等路由在 prefill 确定，生成时不重选。
6. **联邦与能力。** 普通 FedAvg 按当折保留的训练 QA 数加权；方法特有的等权提示、动态 GA、私有参数与部分同步必须保留。G 是下发当前全局模型后对各可见 test 的客户端宏平均；P 是本轮本地训练、聚合、广播全部完成后各客户端模型在各自 test 上的宏平均，保留私有参数/推理状态；U 是当前全局模型对留出来源**全部合规 QA**的评价。各能力跨 4 折等权平均；O=(G+P+U)/3。方法没有私人模型时 P=G，个性化方法不得用服务器模型冒充 P。
7. **评价与选模。** 主指标为 `normalized_em_numeric_preserving_v1`，报告 All/Open/Closed 和各自样本数；保留数字、符号、小数、百分号和单位，不临时添加同义词或模糊匹配。G/U 角色以可见验证 G_val 的 All EM 选模，P 角色以 P_val 的 All EM 选模；`(G_val+P_val)/2` 只作诊断。可见 test、U、O 都不能选轮、调学习率或调方法超参数。G/P/U/O 取同一最佳完整 checkpoint。
8. **轮数与早停。** 最多 200 通信轮；每轮聚合和广播后验证，最少训练 50 轮。未四舍五入的 X_val 只要严格 `> best_X` 就立即保存最佳完整状态，平局保留较早轮；只有 `X_val > stop_ref + 0.001` 才重置早停计数，连续 40 次验证不达此条件且达到最少轮数才停止。每 10 轮及结束/早停保存最新状态。min_delta=0.001 只影响早停，不影响最佳保存。
9. **学习率搜索。** 每个“方法×骨干×留出折”默认试参考学习率的 0.3×、1×、3×；其余条件固定，同等轮次/早停预算。仅用可见 validation 选择学习率和 checkpoint，随后才对胜出候选做 test/U。全部候选的训练、验证与通信成本都要记录。
10. **效率与恢复。** 报最佳轮 `argmax X_val` 与实际停止轮、Params（数量及完整骨干百分比）、Comm.（训练与必要评估的逻辑上下行 payload）、客户端 GPU 峰值 Memory。Comm. 不含初次部署、checkpoint I/O 或网络封装，不称为实测网卡流量；私有优化器状态不参与常规聚合。额外教师、选层、GA 反馈、Ditto 双分支和全套学习率搜索成本单列。保存共享/私有参数、优化器或按方法丢弃状态的累计调度步数、路由/掩码/锚点、RNG、数据/模型/源码身份及选模/早停状态；身份不匹配则不要续训或混合汇总。

## 当前方法矩阵与参数边界

| 范式 | Global 方法 | Personalized 方法 | Unseen-domain 角色方法 |
|---|---|---|---|
| Full FT | `fedavg_vlm`：FedAvg 全参数基线 | — | — |
| LoRA | `fedavglora_vlm`：FedAvg+LoRA | `fedsalora_vlm`：FedSA-LoRA† | `fedpego_vlm`：FedAvg+PEGO† |
| Prompt | `promptfl_vlm`：PromptFL† | `fedpgp_vlm`：FedPGP† | `trip_vlm`：TRIP† |
| Adapter | `fedavgadapter_vlm`：FedAvg+Adapter† | `ditto_vlm`：Ditto-Adapter† | `feddgga_vlm`：FedDG-GA-Adapter† |
| Selective | `selectivelayer_vlm`：Selective Layer FT† | `fedspu_vlm`：FedSPU† | `spider_vlm`：FedAvg+SPIDER‡ |

- **Full FT：**更新 CLIP 视觉塔、原始完整 Projector 与 Mistral-7B；参考 AdamW lr=2e-5，全部共享按 QA 数加权。倒数第二层视觉特征是官方路径，部分末层权重可能没有梯度，不应改特征层来制造梯度。此基线不声称复现 CoVFT 的额外模块或目标。
- **LoRA：**冻结视觉塔与全部 Mistral 原始参数（embedding、RMSNorm、lm_head 等），只训练全部 32 层的 q/k/v/o_proj 与 gate/up/down_proj 上 224 组独立 A/B，及完整预训练 Projector。普通/FedSA rank=alpha=16；PEGO 为 4 组×rank4，scale1、直接求和、不除组数；A 用 Kaiming uniform(a=sqrt(5))、B=0，PEGO 的 A 按同一 rank16 初值拆行。LoRA lr=1e-4、Projector lr=2e-5，AdamW 跨轮保留客户端状态。FedSA 只聚合/广播 A+Projector，B 私有；G/U 用可见客户端 B 的临时等权平均，P 用各自 B，评估所需私有 B 传输另计。PEGO 保留 Preserve+Diversify 正则，默认系数 1e-3。
- **Prompt：**冻结 CLIP 与 Mistral 原始参数，完整训练并共享预训练 Projector；在 LLM 输入 embedding 侧、完整图像 token 之后插入一次 16×4096 的浅层 Soft Prompt，保持掩码、position IDs 和标签同步。PromptFL 共享提示**等权**聚合，Projector 仍按 QA 数加权；FedPGP 共享 sigma+客户端私有 rank4 UV，G/U 只用 sigma，P 用 sigma+本地 UV；TRIP 为 4 组独立专家加权合成 16 个有效提示 token，不把 64 个存储 token 全部插入。Prompt lr=1e-4、Projector lr=2e-5；保留 FedPGP 对比项与 TRIP 教师去偏项。
- **Adapter：**冻结 CLIP 和 Mistral 原始参数，Mistral 32 层各在 FFN down_proj 输出后、外层残差前插入一个独立的 `Linear(4096,256)-Tanh-Linear(256,4096)`；两层无 bias，无新增 LayerNorm，scale=1，输入 dropout=.05，初始化两层均 Normal(0,.02)，上投影不置零。完整 Projector 同时训练；Adapter lr=5e-5、Projector lr=2e-5。FedAvg 全共享；Ditto 有上传 w 与私有 v_i 两套 Adapter+Projector，各客户端各分支独立 AdamW，私人分支附轮初全局锚点的近端项，G/U 用 w、P 用 v_i；FedDG-GA 用可见 validation 的聚合前后反馈更新**下一轮**动态权重，同一权重用于 Adapter 与 Projector。
- **Selective：**冻结 CLIP、token embedding、块外最终 RMSNorm、lm_head；训练预训练完整 Projector，并只选择 Mistral 原始 Decoder Block 参数，不增 LoRA/Adapter/Prompt。候选含 32 层 Q/K/V/O、gate/up/down 及块内 RMSNorm。Layer FT 每客户端每轮从训练集额外探测，服务器联合选 2 个完整 Block，只在选择该块的客户端间加权聚合，并集广播，P=G；FedSPU 每轮按固定映射采样活动神经元及连接，结构校准默认神经元比例约 .25，活动坐标贡献者加权聚合、部分广播、个人历史保留，G/U 用服务器、P 用广播后客户端；SPIDER 只对最后两层 Block（30、31）和 Projector 做梯度重要性、软掩码及固定预训练锚点混合，然后所有候选坐标稠密按 QA 数聚合。Selective 的 AdamW 每客户端**每轮重建**，累计正式优化步的 3% warmup+cosine 继续推进；LLM 与 Projector 参考 lr 均 2e-5，未选坐标不接受梯度、动量或权重衰减更新。

VLM 的常规 AdamW 使用 betas=(.9,.999)、eps=1e-8、weight_decay=0，LoRA/Prompt/Adapter 的状态按客户端/分支跨轮保留；各可训练组按累计步执行 3% warmup+cosine，联合梯度范数裁剪 1.0。原始冻结 Mistral 仍须保留梯度传到可训练 Prompt、Adapter 和 Projector 的通路；冻结 CLIP 可以无梯度提取特征。方法原生特殊目标、私有推理状态及聚合规则详见四份统一框架文档，不得以公共 CE 或普通 FedAvg 替代。

## 代码地图与执行方式

| 位置 | 要读什么 |
|---|---|
| `run_llava_med_benchmark.sh`、`run_llava_next_benchmark.sh` | 仅有的两个当前 VLM shell 实验入口，分别固定骨干；支持 `--plan_only` |
| `tools/vlm/run_vlm_benchmark.py`、`util/vlm/queue.py` | 方法×折×学习率任务计划、调度、候选选择、恢复 |
| `main_vlm.py` | 单方法单折的当前训练/验证/检查点/最终测试主循环 |
| `util/vlm/registry.py`、`util/vlm/*_protocol.py` | 活动 13 方法的注册、角色、精度、默认优化与特殊规则 |
| `network/VLM/`、`alg/VLM/` | 原生 Med/NeXT 网络改造、联邦训练、聚合与私人状态 |
| `datautil/vlm/`、`dataset/VLM/` | QA 加载、固定清单、逐折去重和来源审计 |
| `util/vlm/metrics.py`、`util/vlm/training.py` | 逐题 Normalized EM、宏平均、答案规范化与预测记录 |
| `tools/vlm/summarize_vlm_unified.py`、`result/VLM/` | 当前版本汇总与结果；旧平铺文件不自动成为 v2 留一结果 |

按以下顺序接手具体任务：先看用户的最新要求和实际 VLM shell 调用；再看方法注册表与相应 `VLM_UNIFIED_*.md`；然后沿 main → alg/network → datautil/util 查代码；最后检查固定数据清单、模型身份、输出目录和历史结果的协议版本。当前正式说明：[方法表](docs/VLM_METHODS.md)、[全参+LoRA](docs/VLM_UNIFIED_FULL_LORA.md)、[Prompt](docs/VLM_UNIFIED_PROMPT.md)、[Adapter](docs/VLM_UNIFIED_ADAPTER.md)、[Selective](docs/VLM_UNIFIED_SELECTIVE.md)、[启动器](docs/VLM_LAUNCHERS.md)、[生成](docs/VLM_GENERATION_PROTOCOL.md)、[答案规范化](dataset/VLM/ANSWER_NORMALIZATION.md)、[数据](dataset/README.md)。旧 `util/vlm/legacy.py`、旧 `BENCHMARK_PROTOCOL.md` 的部分段落以及 `archive/` 用于历史复核；不要让它们覆盖当前 v2 设置。

只预览任务或检查数据时可用：

```bash
bash run_llava_med_benchmark.sh 0 all all --plan_only
bash run_llava_next_benchmark.sh 1 all all --plan_only
.venv-vlm-unified/bin/python main_vlm.py --alg fedspu_vlm --backbone llava_med --unseen 0 --data_only
```

shell 第二参数可以是 `all`、`full`、`full_lora`、`lora`、`prompt`、`adapter`、`selective` 或一个方法 ID，第三参数为 `all` 或留出 ID 0..3。默认 `all` 是每骨干 13 方法×4 折×3 学习率候选=156 次训练试验；`--single_lr` 是明确的预算变体。正式入口默认结果为 `result/VLM/<协议版本>/<骨干>/<方法>/unseen<折>_seed<种子>/`，包含每档 LR 的训练状态、选出的 checkpoint、逐题预测与效率记录。汇总时要求同一方法四折齐全，未齐必须标注“阶段性”。不同模型、数据清单、代码/方法协议或早停规则的分数不能合并。

截至 **2026-10-29**，`checkpoints/VLM/llava-med-v1.5-mistral-7b/`、`checkpoints/VLM/llava-v1.6-mistral-7b/` 和 `checkpoints/VLM/clip-vit-large-patch14-336/` 中的 `asset_manifest.json` 都标记 `complete=false`。正式完整 7B 实验必须先通过资产预检；当前的小模型、结构和原生路径测试不代表完整模型性能。任何新工作应先检查该状态是否已变化，并核对目标 GPU 是否获当前用户安排。

## 提交结果时的表述

报告每个骨干和每个方法的完成折数、数据/协议版本、选模 X、G/P/U/O 的 All/Open/Closed 与样本数、最佳轮和实际停止轮、Params、最佳/停止通信量及 GPU 峰值。参数量按共享、每客户端私有和客户端训练总量拆分；教师、额外选层探测、GA 验证、Ditto 双分支和全部 LR 候选的代价单列。最佳轮只表示本方法的验证峰值位置，不表示达到共同性能阈值的收敛速度。

不要把历史 v1 的 `(G_val+P_val)/2` 选模结果、旧平铺 `result/VLM/*_result.txt`、局部 smoke test 或缺少完整资产的结构检查填成当前 v2 四折成绩。若要改变数据、提示、解码、精度、优化器、可训练范围或聚合规则，先把变化作为新的实验配方写入身份与文档，再运行可复现的验证。
