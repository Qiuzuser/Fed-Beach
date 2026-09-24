# 联邦微调实验协议（version 3）

当前 CLIP/VLM 实验使用以下协议。旧实验结果不会因更新代码而自动符合此协议；新启动脚本使用 `CLIP_v3/`、`VLM_v3/`，断点恢复校验协议版本和配置。

| 项目 | CLIP | LLaVA-Med / Mistral-7B |
|---|---|---|
| 最大通信轮数 | 200 | 200 |
| 每轮本地数据遍历 | 默认1 epoch (`wk_iters=1`)；FedSelect保留1次LocalAlt，实际2遍，详见下文 | 1 epoch (`local_epochs=1`；旧 `wk_iters=0` 仅作兼容别名) |
| 每客户端 batch size | 32 | 16 |
| 验证间隔 | 5 rounds，及最后一轮 | 相同 |
| 早停 | patience=8 evaluations，min_delta=0.001，最少50轮 | 相同 |
| 模型精度 | 非量化，BF16 autocast，原始参数通常保持FP32 | 非量化，BF16权重 |
| 性能指标 | BACC，即真实标签中各类别召回率的平均 | Normalized Exact Match Accuracy |

各方法保留独立的优化器、学习率和结构参数配置。这些配置本身不证明已在当前任务上达到最优；若论文声称调参最优，应另提供仅基于可见验证集的搜索范围、预算和记录。VLM 的 Full FT、Surgical FT、FedSelect 使用8-bit AdamW优化器状态；这不是模型权重量化，但属于显存口径的一部分。

CLIP FedAvg+LoRA已按指定官方CLIP-LoRA配置校正：双塔所有层Attention Q/K/V，r=2、alpha=1、alpha/sqrt(r)缩放、双塔LoRA dropout=0.25；AdamW lr=2e-4、wd=0.01，逐本地更新余弦退火至1e-6。A/B分别按可见训练样本数加权聚合。其余方法的聚合口径仍依各自实现，当前运行中的全参数FedAvg仍为等权；跨方法比较时需披露这种差异。原few-shot训练步数适配为本协议的200轮×1本地epoch，细节和依据见[CLIP FedAvg+LoRA核对说明](docs/CLIP_FedAvg_LoRA.md)。

CLIP FedSA-LoRA采用官方GLUE分类配方：SGD lr=0.02、momentum=0、wd=0，无调度；r=8、alpha=16、alpha/r缩放、双塔LoRA dropout=0.05，Q/K/V分别采样。A按可见训练样本数加权聚合并广播；B保持私有，仅评估时对可见客户端B做算术平均构造G/U模型。双塔全层Q/K/V、BiomedCLIP和本协议预算属于迁移适配；官方MNLI学习率不等于当前CLIP任务的已验证最优值。依据与实现见[CLIP FedSA-LoRA核对说明](docs/CLIP_FedSA_LoRA.md)。

CLIP FedAvg+PEGO（`fedpego`）：双塔全层Q/K/V，每投影N=4、每组r=4；Adam lr=5e-4、wd=0，无调度，单位缩放、无LoRA dropout，正则系数1e-3。Preserve和Diversify采用官方发布代码的L1矩阵乘积方向，并扩展到K和文本塔；所有层/投影/group的A/B分别按可见训练样本数聚合并广播。原论文为图像Q/V加分类头，本实现为双塔CLIP适配。额外参数量对照可手动使用`--alg fedavglora --lora_r 16`并指定独立输出目录；两者均为1.769M参数，但计算量和优化配方不同，该对照不列为独立主表方法。新增方法均开启详细记录、每10轮保存最新权重。公式差异、损失记录及用法见[PEGO实现说明](docs/CLIP_FedAvg_PEGO.md)。

CLIP PromptFL仅训练输入文本编码器前的16个通用Context Vectors，完整CLIP权重冻结并保持骨干eval模式。采用官方SGD lr=0.001、momentum=0.9、wd=5e-4；每客户端首个本地epoch以1e-5 warmup，然后按累计本地epoch做cosine，T_max=200×1，保留官方WARMUP_RECOUNT语义。可见客户端ctx等权平均、只广播ctx；COVIDXR按对应客户端类别重建固定文本后缀，保留learned ctx。四个入口开启完整记录并每10轮保存最新权重。依据、源码限制和日程适配见[PromptFL核对说明](docs/CLIP_PromptFL.md)。

CLIP FedPGP的文本输入Context为σ+UV：按可见客户端训练样本量n_i/Σn_j聚合、下发σ，U/V留在各客户端，留出客户端完全不参与聚合。G/U使用仅含σ的全局Prompt，P使用广播后σ及本地U/V。COVIDXR按客户端类别及顺序重建Prompt后缀、固定参考文本和attention mask；服务器评估结束后恢复原类别。冻结图像塔、文本塔和投影始终保持eval模式，梯度仍通过文本编码器传向σ/U/V。修正前的checkpoint不能自动续训为本版本；样本数与聚合权重也参与恢复校验。既有bottleneck=4、SGD恒定lr=0.001等超参数保持不变。

CLIP TRIP（`tripclip`）：默认4个文本Prompt专家、每个4个Context token，与当前PromptFL的16个token保持相同可训练参数量；可通过`TRIP_EXPERTS=8 TRIP_N_CTX=32`选择官方脚本预算。冻结完整CLIP，只训练专家；读取冻结视觉Transformer的CLS及patch token，以容量约束聚类、固定正交键和Hungarian匹配得到逐图Prompt权重。训练/推理容量系数1/2，60模板零样本教师软交叉熵系数1；官方AdamW lr=5e-4、betas=(0.9,0.98)、eps=1e-7、wd=0.01，每轮重建优化器，lr乘0.8，无实际warmup。按可见训练样本数逐专家聚合，只传专家参数。G/P/U采用实际广播的全局专家，使用BACC；官方脚本附加的历史平均模型不替代本协议全局模型。所有划分采用固定CLIP预处理，留出图像独立路由，不做跨图/跨域拟合。完整来源、记录与适配见[TRIP说明](docs/CLIP_TRIP.md)。

CLIP FedCLIP按PersonalizedFL官方`fedclip/methods/fed_at_clip.py`（commit `441670edb574`）校正训练目标与Adam生命周期：每张图像取其类别文本，保留重复类别，构成B×B图文相似度矩阵，训练loss为图到文/文到图两方向对角交叉熵的平均；跳过B=1的batch。训练loss按实际参与更新的batch平均，全部跳过时记0且不更新；验证/测试仍用类别交叉熵和BACC，因此训练loss与评估loss并非同一目标。Adam默认lr=5e-5、betas=(0.9,0.98)、eps=1e-6、wd=0.2，无调度，每通信轮重置，轮内本地epoch共用状态。直接指定`--alg fedclip`默认使用`biomedclip_fedclip`，显式超参数覆盖会记录在配置中。冻结文本特征在eval+no_grad下缓存，视觉骨干保持eval，仅训练输出特征的Linear→Tanh→Linear→Softmax门控Adapter。继续保留当前`a photo of a {name}.`模板、医学图像增强及可见客户端等权聚合；后者匹配官方发布代码，但与论文公式9的样本加权不同。保存每个客户端的优化器所属轮次；新增训练配置指纹，旧分类loss/随机文本缓存checkpoint不能自动续训为新版。上述设置不代表在医学数据集上已调参至最优。

CLIP FedMedCLIP主入口`fedmedclip`采用完整masked FAM、私有masked MLP与三项联合目标：B×B双向图文对比CE + 私有分类CE + 0.04×双向类别KL（T=2，双向等权）。AdamW采用官方代码默认FAM lr=5e-4、MLP lr=1e-4、betas=(0.9,0.98)、eps=1e-6、wd=0.02，每轮重建且两组lr逐轮乘0.97。仅可见客户端FAM等权聚合，以FP16+zlib编码上下行；阈值完整参与训练、聚合和传输。G/U用服务器FAM，P用广播后FAM与私有MLP的标准熵融合。旧兼容别名和FAM-only消融入口已归档；旧checkpoint不兼容。可学习掩码梯度、标准熵及通信解码模板包含明确修正，论文与代码差异、预处理和复现依据见[FedMedCLIP说明](docs/CLIP_FedMedCLIP.md)。四个入口开启详细记录、每10轮保存最新checkpoint。

CLIP Selective Layer FT（兼容标识 `lastkblocks`）采用官方 `pro` 的客户端梯度评分与服务器联合选层，只允许更新视觉 Transformer Blocks 原始参数，包含块内 LayerNorm；文本侧、Patch Embedding、最终视觉投影及其余块外参数冻结，类别文本固定。SGD lr=0.01、momentum=0、wd=0，无衰减；每客户端预算1块、每轮重新选层，λ=10来自论文DomainNet设置（官方裸CLI默认λ=0），默认全本地训练batch探测。按每层参与选择的可见客户端训练样本数加权聚合，并将变化层并集广播给所有可见客户端，因此广播后G=P。显存与耗时包含额外梯度探测；通信包含层参数上下行、FP32分数上传和int64索引下发。保留本协议200轮×1优化epoch×batch32，四个入口详细记录、每10轮保存最新权重。官方代码缺陷修正、论文/代码目标差异与迁移范围见[Selective Layer FT说明](docs/CLIP_Selective_Layer_FT.md)，历史固定末尾层结果不能作为新版结果。

CLIP 按客户端做 n 折留一域实验，最终报告各折均值及标准差。VLM 固定 SLAKE 六个可见客户端，保留原始 train/validation/test 中的中英文问答；VQA-RAD 的 train+test 合并作为唯一泛化评估集，不参与训练、调参或选模。VLM 不做六折留一域。

Fed-ISIC2019：按原始 `center` 保留六个客户端。可见客户端完整保留原始 train，将原始 test 按 `seed` 随机打乱后平分为 validation/test，整体约为80%/10%/10%；原始 test 为奇数时，validation 向下取整，多出的一张归 test。该抽样不按类别分层。留出客户端的原始 train+test 全部用于U评估，不参与训练或验证选模。划分在加载时完成，不改写原始 Parquet。checkpoint 配置记录 `isic2019_train80_test_halves_v1`，旧70%/10%/20%划分的checkpoint不能用于续训；新划分实验应使用独立的 `CLIP_SAVE_DIR`，避免与旧结果混合。

本地ISIC源数据核验：样本文件名不重叠不代表图像内容完全不同。按图像字节SHA256检查，客户端0的原始train/test共享16组相同图像，客户端5共享1组；seed=0的新validation/test在客户端0共享2组相同图像（文件名不同）。当前按原始样本记录划分，保留这些源数据重复，未实施去重或按重复图像分组。

ISIC类别文本与官方GroundTruth核对后采用0=Melanoma、1=Melanocytic nevi，其余标签顺序不变；类别名称进入checkpoint配置指纹。ISIC FedAvg入口启用`--record_details`，记录实际优化器配置、源码快照、样本划分清单、逐轮本地loss及自动曲线，并在每个评估轮记录G/P/U/O和客户端明细；选模仍只用验证X。具体文件见实验输出目录README。

G：同一个当前全局模型在各可见客户端测试集的性能宏平均。P：聚合、广播后的各客户端模型在各自测试集的性能宏平均，保留方法定义的私有参数。没有私有参数的方法可能 P=G。U：当前全局模型在整个留出域的性能。O=(G+P+U)/3。

验证 X=(G_val+P_val)/2，只使用可见客户端的 validation。每个严格新高都保存最佳 checkpoint，包括不足 min_delta 的小幅新高。`early_stop_ref` 独立保存，只有 X > early_stop_ref + min_delta 时更新并清零未改善计数；其他评估均累加计数。实际轮数达到50且计数达到8时停止；patience 从第一次评估开始累计，最佳 checkpoint 可以在50轮之前。测试 G/P/U/O 不参与选轮。最佳值、早停基准和计数分别存储并恢复。

CLIP最新checkpoint由`--checkpoint_every`独立控制，训练入口默认每5轮，ISIC FedAvg和四个CLIP数据集的FedAvg+LoRA、FedSA-LoRA启动配置为每10轮；正常结束或早停轮额外保存。验证仍默认每5轮，最佳checkpoint按验证X严格新高立即保存，不受最新checkpoint间隔限制。启用`--record_details`时，每轮每客户端的训练loss与耗时照常追加记录。保存间隔不改变训练预算和选模规则，也不改变checkpoint的训练配置兼容性。

CAMELYON17-WILDS：五家医院内部按患者分组，以训练/验证/测试80%/10%/10%为软目标；患者完整性优先，不强求图像比例。准备工具逐图核查RGB内容SHA256，同院重复内容连接的患者整体分组，跨医院重复直接报错。固定清单由所有方法、种子和留一折复用，忽略原始WILDS的split字段。每折留出医院全部图像只用于U，可见医院以validation选模、test评价G/P。协议名和划分SHA256进入checkpoint指纹，旧划分不可续训；默认结果目录改为`CLIP_v3/Camelyon17_patient_80_10_10/`。患者和图像清单、实际比例及审计方法见[划分说明](docs/CAMELYON17_SPLIT.md)。这是自定义联邦划分，引用SiloBN的患者隔离原则，不宣称使用其原始FL-C17划分。

GDRBench：保留APTOS、DEEPDR、FGADR、IDRID、MESSIDOR、RLDR六域的官方`train.txt`完整不变，将官方`crossval.txt`按类别分层平分为validation/test，整体约80%/10%/10%。固定划分种子0，与训练种子独立，所有方法及留一折复用；奇数样本多出的一张归test。可见域用validation选模、test评价G/P，留出域全部train+crossval只用于U。协议`gdr_official_train_crossval_halves_v1`与实际成员/标签指纹进入checkpoint校验，旧70%/10%/20%划分不可续训；默认结果目录为`CLIP_v3/GDR_official_train_crossval_halves/`。这是保留官方训练集的自定义验证/测试划分，路径不重叠不等于已经确认患者或图像内容隔离。具体数量、来源和记录见[GDR划分说明](docs/GDR_SPLIT.md)。

| 效率字段 | 口径 |
|---|---|
| Best Round | 验证 X 严格最大 checkpoint 的通信轮数，平局保留较早轮 |
| Actual Rounds | 实际完成的训练通信轮数，包括最佳轮之后为判断早停而执行的轮次 |
| Trainable Params (M / % of full BiomedCLIP) | 客户端可训练参数，包括共享、私有和新增模块；百分比分母固定为加载原始完整双塔 BiomedCLIP 时的参数总量，不包含后来插入的模块。主表用可见客户端均值，结果文件另存各客户端值和实际驻留参数量 |
| Comm. through stop | 全部可见客户端上下行字节数，累计到实际停止轮。默认按张量 numel × element_size 估算；FedMedCLIP按实际FP16+zlib编码包长度统计，含字段元数据和压缩开销。包括训练交换、Selective Layer FT的选层分数/索引及下述FedSA评估的B上传；排除初始化骨干分发、集中模拟评估分发、指标标量、网络协议开销，默认张量估算还排除序列化开销；不是实测网络流量 |
| Training Memory (client max) | 截至停止轮，各客户端训练阶段 PyTorch 峰值已分配显存的最大值；CLIP扣除同进程其他常驻模型。不是 reserved 显存或 nvidia-smi 总占用；评估和生成峰值未纳入 |

最佳 checkpoint 内仍保存当时的效率快照；最终结果文件和汇总主表使用实际停止时的通信和训练显存快照。VLM 参数百分比分母仍为该 VLM 实例的完整模型参数量；“完整双塔 BiomedCLIP”统一参考分母仅用于 CLIP 表。

SLAKE沿用现有六组部位/模态划分，原规则没有覆盖 Lung+MRI，不因本次取消语言过滤而重新分组。当前本地Arrow数据因此仍有79条记录不在六组内（英文40、中文39），加载时会报告；保留的 train/validation/test 条数分别为9773/2091/2085。这里的“保留中英文”不代表修改了原部位分组边界。

FedSA-LoRA：训练聚合 A（VLM还包括connector），客户端保留各自 B。每次完整评估开始时，仅收集可见客户端的 B 一次，形成服务器平均 B，并供该次 G 验证及必要的 G/U 测试复用。每次收集计入上传量；B 不广播覆盖客户端的私有 B。此协议中 B 会为评估上传，不能宣称 B 从不离开客户端。CLIP 留出客户端的 B 不参与平均或通信计数。

CLIP FedSelect现仅对视觉Transformer Blocks原始参数逐元素划分共享/私有，含块内LayerNorm，不再使用Adapter；其他部位冻结，固定同一类别文本模板。官方MaskLocalAltSGD lr=0.05、无momentum/wd/scheduler，每通信轮重建。每轮1次LocalAlt，即私有参数完整1遍＋共享参数完整1遍，实际2遍数据，明确作为统一1-epoch预算的例外；发布CLI默认15次循环并未照搬。保留官方p=25%、α=80%的逐weight软阈值（bias保持共享）、每3轮更新掩码，第4轮后首次生效；本轮旧掩码用于聚合。共享位置仅在贡献该位置的可见客户端间等权平均，全私有位置在服务器置零。P用广播后保留私有值的客户端，G/U用服务器，最终轮也执行聚合与广播。Params计共享＋私有全部候选，约85.05M(43.42%)；Comm计共享值上下行及bool掩码上传。论文/代码差异、G/U解释和适配见[FedSelect说明](docs/CLIP_FedSelect.md)。VLM FedSelect不属于本次修改范围；其梯度探测、FedDAT多次前后向等开销仍按各自实现记录。

CLIP-AST（`clipast`，显示为 FedAvg + CLIP-AST†）：按官方代码保留双塔Transformer原参数选择与CE+图像L1+文本L1+logits KL目标，三个系数默认1，KL除以B×C。AdamW lr=2e-5、betas=(0.9,0.999)、eps=1e-4、wd=0.01，按本地优化步余弦退火。每个可见客户端额外搜索1 epoch，按样本数汇总二阶矩导出的自适应学习率分数，每层选6/16个张量；随后重置为预训练权重，进入200轮×1本地epoch的FedAvg。图文嵌入、块外参数和最终投影冻结。这是此前视觉单侧Selective范围的明确例外，不能宣称所有Selective方法位置相同。搜索训练、冻结教师显存及分数/索引通信均计入相应成本；轮数另注明“1次选择阶段 + R轮”。完整来源、适配和记录见[CLIP-AST说明](docs/CLIP_FedAvg_AST.md)。

实验只保留五个启动入口：`run_isic_benchmark.sh`、`run_gdr_benchmark.sh`、`run_camelyon17_benchmark.sh`、`run_covidxr_benchmark.sh`、`run_vlm_benchmark.sh`。四个 CLIP 脚本的接口相同：`bash 脚本 GPU_IDS [all|方法名] [all|留出客户端编号]`，分别运行6/6/5/5折。`all` 为[当前13方法](docs/CLIP_METHODS.md)：FedAvg全参数基线，加LoRA、Prompt、Adapter、Selective各三种；各方法也可单独指定，取消`extended`选项。每张GPU一个串行队列，不同方法/折分配到不同GPU。默认数据父目录为 `/data/zlh/databases/`，可用 `CLIP_PYTHON`、`CLIP_DATA_ROOT`、`CLIP_SAVE_DIR`、`CLIP_SEED` 覆盖环境配置。

VLM 接口：`bash run_vlm_benchmark.sh GPU_IDS [all|方法名]`，例如 `bash run_vlm_benchmark.sh 0,1,2,3 fedavglora_vlm`。`all` 运行现有12个方法；方法之间串行，每个方法使用所列GPU分配客户端。可用 `VLM_PYTHON`、`VLM_MODEL`、`VLM_DATA_ROOT`、`VLM_SAVE_DIR`、`VLM_SEED` 配置。五个脚本默认启用兼容checkpoint恢复，重复调用同一命令即可续训。Slurm直接用 `sbatch` 加本集群资源选项提交这五个脚本，不再保留单方法、补跑或Slurm包装入口。`--help` 可查看方法清单，不会启动训练。

VLM EM归一化规则：小写、去除ASCII标点、合并连续空白后比较完整字符串。中文问答保留原文，不翻译，也不将同义词视为完全匹配。
