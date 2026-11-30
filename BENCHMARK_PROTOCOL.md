# 联邦微调实验协议（version 3）

**2026-11-30 当前 VLM 协议：**两个LLaVA骨干分别运行1个全参数、3个LoRA、4个Prompt、3个Adapter、3个Selective，共14方法，每骨干4折、默认单档LR=1e-4，共56次训练。主参数与完整共享Projector均为1e-4，AdamW betas=(.9,.98)、eps=1e-8、普通权重衰减.01，物理batch64、累积1次，每客户端每轮重建优化器和10% warmup＋线性衰减日程。Open采用LLaVA-Med词Recall，Closed采用规范化参考答案子串Acc，两类按题数加权得到All，再对可见客户端宏平均。LoRA使用CLIP有效23层＋Mistral32层的Q/V低秩参数；Adapter在两端23＋32个完整Block输出插入；Last2/SPIDER选择视觉21/22与语言30/31，FedSPU在两端分别选择原始参数；上述三类均完整训练Projector。PromptFL/FedPHA/f-KgCoOp/TRIP仅训练输入端软提示＋Projector，原始视觉塔和LLM冻结。全参/LoRA、Adapter、Selective为v5，Prompt为v4；下文VLM v2/v3训练范围和旧指标属于历史记录。当前入口及命令以[README](README.md)、[VLM上下文](VLM_AGENT_CONTEXT.md)、`util/vlm/registry.py`和各范式协议代码为准。

**2026-11-28 当前 SAM/MedSAM 协议：** `sam_unified_mask0_adamw_cosine_v4`。原生 mask0、无新增任务头；普通 BCE＋soft Dice（1:1、平方分母、平滑1e-5、逐图计算后平均）。统一 AdamW lr=1e-4、betas=(0.9,0.999)、eps=1e-8、weight_decay=0.1，按每客户端/分支累计优化步数余弦降至1e-6，总周期200个本地 epoch；无 warmup、无梯度裁剪，优化器与调度状态跨轮保留且不参与聚合。FedSA 仅聚合 A，B 私有，G/U 临时等权平均 B，不再训练或选择额外任务头。Prompt 主组合为 FedVPT、Ditto–VPT、TRIP；Adapter 为 FedAvg–Adapter、Ditto–Adapter、FedSDAF；Selective 为 FedLastK、FedSPU、FedSPIDER。FedLastK 使用编码器6＋解码器2＋完整 neck；FedSDAF 使用192/64维私有交互，18.27M可训练参数。下文标注 legacy 或旧 SAM/Fundus 的段落保留历史来源，当前执行范围以 `util/sam/protocol.py`、方法实现和结果身份信息为准。

**2026-11-05 当前CLIP分类协议：** FedAvg全参、LoRA三方法、PromptFL/PromptFolio/TRIP-CLIP、
CLIP-Adapter/pFedMMA(5–12层)/FedCLIP在两个底座均默认使用图文类别CE＋共享Linear分类CE，权重1:1。
线性头由服务器统一初始化，weight/bias按训练样本数聚合；推理采用两分支softmax概率等权融合。
FedCLIP另外保留原生batch内配对对比损失，系数1；PEGO正则、TRIP蒸馏和方法私有状态继续保留。
主指标、选模和早停统一为ACC，BACC仅辅助；Zero-shot保留原生图文预测，不融合未训练的线性头。
GDR结果使用`result/BiomedCLIP_ACC/方法名/`与`result/OpenAI_CLIP_ACC/方法名/`。
以下原方法结构、参数量和历史目标描述不含本次新增共享头；当前分类/评测口径以
[双头ACC协议](docs/CLIP_ACC_CLASSIFIER_HEAD.md)为准。旧单头结果不会自动变为新协议结果。

2026-11-08 CLIP Selective：FedAvg Last-k(k=4)、FedSPU、FedAvg+SPIDER-CLIP在两底座统一
AdamW lr=6e-5、eps=1e-8、betas=(.9,.999)、wd=.1，客户端FP32矩与step跨轮保留、保存恢复、不聚合。
三方法均训练共享Linear，图文类别CE＋Linear CE（1:1），等权概率融合，默认AUC；无warmup/裁剪，余弦至0。
FedSPU保留活动坐标与部分同步，矩按原始坐标映射、step按原始张量累计；SPIDER保留视觉预训练回退，分类头不回退。
动态Layer FT和AST保留历史单头、lr=2e-5/eps=1e-4/wd=.01及每轮重建AdamW配方。
Layer FT每轮选1个Block，AST额外1 epoch后每Block选6/16个张量；
FedSPU按神经元端点选择，p=.5对应约25%的活动标量，P在轮末部分下载后评估。
详见[当前Selective框架](docs/CLIP_UNIFIED_SELECTIVE.md)。下文旧SGD选层、双塔AST和BF16配置仅作历史溯源。

CLIP Adapter默认方法为CLIP-Adapter（G）、pFedMMA第5–12层（P）、FedCLIP（U），FedCLIP＋GA†和FedMedCLIP保留显式入口，均接入双骨干FP32统一入口。CLIP-Adapter保留官方无bias的512→128→512双ReLU MLP，固定0.2残差融合，使用全类别CE和样本数加权FedAvg，P=G，G_val选模；仅训练131,072个参数，详见[CLIP-Adapter](docs/CLIP_Adapter.md)。pFedMMA保留双塔内部并行Adapter及原生梯度缩放，只聚合共享中间投影；P使用广播后的共享参数和本地私有上下投影，G/U使用临时样本加权私有投影均值。后者为本基准扩展，私有参数的评估上传/临时均值下发计入Comm，且不覆盖客户端私有参数或Adam状态。默认第5–12层、r=32、alpha=.001，统一持久AdamW及P_val选模，详见[pFedMMA](docs/CLIP_pFedMMA.md)。FedCLIP使用样本数加权聚合门控模块与原生batch图文对比损失，以G_val选模；默认三方法统一初始lr=0.001、eta_min=0、weight_decay=0.1、关闭warmup，独立客户端AdamW状态跨轮保留且不聚合。保留的GA采用公开源码的动态权重，以源validation BACC反馈并保存下一轮权重，详见[统一Adapter框架](docs/CLIP_UNIFIED_ADAPTER.md)。

CLIP当前全参/LoRA/Prompt/Adapter双骨干入口使用独立版本 `clip_isic_dual_unified_v1`，FP32关闭AMP/TF32、每轮验证、G/U选G_val、P选P_val。全参数FedAvg使用基础lr=0.00001；三个LoRA方法及默认Adapter三方法使用基础lr=0.001；默认Prompt三方法使用基础lr=0.0006。上述方法统一使用AdamW、weight_decay=0.1，标准启动每折单档，关闭warmup，按本地累计步数余弦衰减；LoRA使用eta_min=1e-6，全参及默认Prompt/Adapter使用eta_min=0。优化器状态每客户端独立、跨轮保留且不聚合。其余方法的三档LR仅用可见validation选择。具体配置见[全参/LoRA框架](docs/CLIP_UNIFIED_LORA.md)和[Prompt框架](docs/CLIP_UNIFIED_PROMPT.md)。下文原CLIP的BF16、5/8评估设置属于历史入口。

CLIP Prompt默认个性化方法为PromptFolio，FedPGP保留独立入口。PromptFolio联合训练两组16-token提示，只对共享提示按训练样本数聚合；P使用广播后的共享与私有提示分别编码、归一化后的0.8/0.2特征混合（不再归一化），G/U仅使用共享提示。采用统一FP32、持久AdamW与P_val选模协议，θ及完整私有/优化器状态进入断点校验。FedGDR协议为`clip_gdr_dual_unified_v2`，与ISIC分别固定类别及文本。来源和适配见[PromptFolio](docs/CLIP_PromptFolio.md)。

SAM当前Nuclei实验使用独立版本 `sam_unified_mask0_adamw_cosine_v4`：G/U方法以G_val选模，P方法以P_val选模；
X_val表示实际选模分数，balanced_val另记G/P平均。普通BCE＋soft Dice，全参数与四类PEFT统一持久客户端AdamW及累计步数余弦日程。
具体设置与入口见 [LoRA](docs/SAM_UNIFIED_LORA.md)、[Prompt](docs/SAM_UNIFIED_PROMPT.md)、
[Adapter](docs/SAM_UNIFIED_ADAPTER.md)、[Selective](docs/SAM_UNIFIED_SELECTIVE.md)。
当前方法矩阵见 [SAM方法表](docs/SAM_METHODS.md)；Selective主组合为FedLastK、FedSPU、FedSPIDER，Late FT与GPS保留显式对照。
下文旧SAM/Fundus配方用于legacy结果溯源。

SAM当前通信口径为`sam_distributed_evaluation_comm_v3_mask0`：FedSA额外计入私有B上传及
临时平均B向可见客户端的下载，无新增任务头；FedSPU计入G评估所需全局编码器补集下载；GA每客户端每轮
额外上传两个FP64反馈分数。训练广播已包含的参数不重复计费。结果与断点固定源码SHA256，
不同代码/通信版本不混合汇总；七折未完成时只显示阶段统计。

SAM Selective的个性化方法`fedspu_sam`已接入：编码器约50%活动标量坐标、有效Mask Decoder始终训练，原生mask0且无任务头，
客户端持久AdamW按坐标实际更新次数校正。原方法的部分下载提前到轮末，P使用已广播模型；
掩码和状态完整恢复，通信包含活动参数与神经元索引。细节见 [FedSPU–SAM](docs/SAM_FedSPU.md)。

SAM Selective历史GPS对照`fedavggps_sam`：按源客户端训练图像平均的有符号梯度，
为每个编码器输出神经元选择top-1连接，掩码固定；线性bias及有效解码器/任务头完整训练。
按统一Adam配方保留客户端状态，选参开销单列并计入总通信；第0轮checkpoint防止重复选参。
默认4,091,621个活动参数，保留原GPS稀疏预算，不宣称与50%编码器预算相等。
详见 [FedAvg+GPS–SAM](docs/SAM_FedAvg_GPS.md)。

当前 CLIP/VLM 实验使用以下协议。旧实验结果不会因更新代码而自动符合此协议；新启动脚本使用 `CLIP_v3/`、`VLM_v3/`，断点恢复校验协议版本和配置。

以下VLM v2/v3配置保留历史来源；当前14方法、双端微调与评分以本文开头的2026-11-30说明为准。当时为FedAvg全参数基线与四类各3种方法，共13种。

VLM LoRA v2统一224处Q/K/V/O、gate/up/down注入；普通/FedSA为r=alpha=16，PEGO为4×rank4，全部scale=1、dropout=0，A为对齐Kaiming初值、B为0。完整训练预训练Projector。FedAvg/PEGO按训练QA数聚合全部A/B及Projector；FedSA只聚合A/Projector，B私有，G/U临时等权平均B且不回写。统一持久客户端AdamW：A/B lr=1e-4、Projector lr=2e-5、betas=(.9,.999)、eps=1e-8、wd=0、3% warmup+cosine、clip=1。PEGO保留精确分块Preserve/Diversify L1目标。详见[LoRA统一框架](docs/VLM_UNIFIED_FULL_LORA.md)。

VLM Prompt v2统一16个图像序列后的浅层提示，完整训练并共享Projector。PromptFL提示等权，FedPGP共享sigma及TRIP专家按QA数加权，所有Projector按QA数加权；FedPGP的U/V保留私有。提示/因子/专家lr=1e-4、Projector lr=2e-5，其余精度与持久AdamW、调度、裁剪同上。固定教师Projector和TRIP路由键保存恢复；prefill路由一次，生成复用KV cache。详见[Prompt统一框架](docs/VLM_UNIFIED_PROMPT.md)。

上述两个v2框架按角色选模：FedSA/FedPGP用P_val，其他方法用G_val；G/P平均只诊断。每轮广播后验证，未舍入严格新高保存，0.001只控制早停参考；最大200、最少50轮、40次不改善早停，last每10轮及结束补存。旧平均选模/冻结Projector版本不能恢复为v2结果。

VLM Adapter当前默认为 `fedavgadapter_vlm`、`blend_vlm`、`mmapp_vlm`，共同采用32个LLM FFN输出插入点、完整预训练Projector和v3公共优化设置（AdamW lr=1e-4、batch64、每客户端每轮重建状态、10% warmup及线性衰减）。BLEND使用P_val，FedAvgAdapter与MMA++使用G_val。MMA++只在LLM中为图像／文本token设置独立上下投影、共享256维中间投影，答案/EOS CE按token数归一化，停止梯度参考的尺度一致性按QA数归一化；训练尺度.01、推理尺度.005、权重1来自官方跨域配置。推理尺度在运行身份中预先固定，U不参与训练、调参或选模。所有MMA++ Adapter与Projector按训练QA数FedAvg，P=G。Ditto和FedDG-GA保留显式历史入口。细节见[统一框架](docs/VLM_UNIFIED_ADAPTER.md)、[BLEND](docs/VLM_BLEND.md)、[MMA++](docs/VLM_MMA_PLUS_PLUS.md)。

VLM Selective当前默认三方法为FedAvg＋Last2／FedSPU／SPIDER，共用原生Med/NeXT双骨干v3框架。非量化BF16 autocast、FP32主参数/梯度/Adam moments、关闭TF32；每客户端每轮重建AdamW并丢弃轮末状态。LLM/Projector参考LR均1e-4、betas=(.9,.98)、eps=1e-8，普通矩阵wd=.01而bias/RMSNorm为0；10% warmup＋本地线性衰减至0、clip=1，实际batch64、累计1次，每轮本地epoch1。四源留一、每轮广播后验证，Last2/SPIDER用G_val、FedSPU用P_val；最大200轮、最少50、patience40，严格新高保存与min_delta=.001早停参考分开。见[VLM Selective统一框架](docs/VLM_UNIFIED_SELECTIVE.md)。

FedAvg＋Last2固定训练LLM最后两个完整Decoder Block（索引30/31，含Attention、MLP和块内RMSNorm）及完整共享Projector，冻结视觉塔、前30层、embedding、块外最终RMSNorm、LM head和NeXT image_newline。全部更新参数按训练QA数FedAvg、完整广播，P=G；无梯度探测、动态选层或锚点混合。更新总量457,203,712，与FedSPU默认每轮活动量相差49,152。动态Layer FT保留显式历史入口，退出默认矩阵。见[Last2说明](docs/VLM_FedAvg_Last2.md)。

FedSPU在32个Blocks随机选择活动神经元及关联坐标，默认按2/32标量预算校准p=.25，完整Projector共享。活动贡献客户端之间逐坐标QA加权，未覆盖服务器值保留，部分广播保留个人历史；P用个人模型，G/U用服务器。额外G补集下载计入通信，不覆盖私有历史。机制见[FedSPU](docs/VLM_FedSPU.md)。

SPIDER候选末两层原始参数及完整Projector，默认457.2M；每step保留源码有符号梯度求和、重要性比较、软掩码及固定预训练FP32锚点混合。全部候选含回退坐标按QA数稠密FedAvg，P=G；通信按FP32稠密载荷计数，不以掩码非零比例冒充压缩收益。共同优化配方替代旧2e-4/2e-5、linear无warmup；论文0.85动量与发布代码求和差异保留披露。见[SPIDER](docs/VLM_SPIDER.md)。

| 项目 | CLIP | LLaVA-Med / Mistral-7B | SAM ViT-B |
|---|---|---|---|
| 最大通信轮数 | 200 | 200 | 200 |
| 每轮本地数据遍历 | 默认1 epoch (`wk_iters=1`)；方法额外探测/选择阶段单列 | 1 epoch (`local_epochs=1`；旧 `wk_iters=0` 仅作兼容别名) | 1 epoch |
| 每客户端 batch size | 32 | 16 | 4 |
| 验证间隔 | 5 rounds，及最后一轮 | 相同 | 相同 |
| 早停 | patience=8 evaluations，min_delta=0.001，最少50轮 | 相同 | 相同 |
| 模型精度 | 非量化，BF16 autocast，原始参数通常保持FP32 | 非量化，BF16权重 | 非量化，FP32，不用AMP并关闭TF32 |
| 性能指标 | BACC，即真实标签中各类别召回率的平均 | Normalized Exact Match Accuracy | Dice，OD/OC两类平均 |

各方法保留独立的优化器、学习率和结构参数配置。这些配置本身不证明已在当前任务上达到最优；若论文声称调参最优，应另提供仅基于可见验证集的搜索范围、预算和记录。VLM 全参数 FedAvg 使用普通 PyTorch AdamW，其余方法按各自说明记录优化器及显存开销。

VLM FedAvg 全参数基线解冻 CLIP 视觉编码器、Projector 和完整 Mistral-7B，修复 LLaVA 视觉前向的 `no_grad` 截断。参考 CoVFT 的 Full-FT 基线：AdamW lr=2e-5、betas=(0.9,0.999)、eps=1e-8、wd=0，3% warmup 后逐本地更新 cosine 衰减。三部分参数按可见客户端训练问答数聚合，P 使用广播后的同一个全局模型，故 G=P。每客户端每轮重置 Adam 状态，200轮×1 epoch×batch16 是联邦适配预算；不引入 CoVFT 的 CVE/CoMoE。旧冻结视觉塔 checkpoint 不兼容；完整配置、官方来源和最后层特征路径说明见 [VLM FedAvg 核对](docs/VLM_FedAvg.md)。

CLIP FedAvg+LoRA已按指定官方CLIP-LoRA配置校正：双塔所有层Attention Q/K/V，r=2、alpha=1、alpha/sqrt(r)缩放、双塔LoRA dropout=0.25；AdamW lr=2e-4、wd=0.01，逐本地更新余弦退火至1e-6。A/B分别按可见训练样本数加权聚合。其余方法的聚合口径仍依各自实现，当前运行中的全参数FedAvg仍为等权；跨方法比较时需披露这种差异。原few-shot训练步数适配为本协议的200轮×1本地epoch，细节和依据见[CLIP FedAvg+LoRA核对说明](docs/CLIP_FedAvg_LoRA.md)。

CLIP FedSA-LoRA采用官方GLUE分类配方：SGD lr=0.02、momentum=0、wd=0，无调度；r=8、alpha=16、alpha/r缩放、双塔LoRA dropout=0.05，Q/K/V分别采样。A按可见训练样本数加权聚合并广播；B保持私有，仅评估时对可见客户端B做算术平均构造G/U模型。双塔全层Q/K/V、BiomedCLIP和本协议预算属于迁移适配；官方MNLI学习率不等于当前CLIP任务的已验证最优值。依据与实现见[CLIP FedSA-LoRA核对说明](docs/CLIP_FedSA_LoRA.md)。

CLIP FedAvg+PEGO（`fedpego`）：双塔全层Q/K/V，每投影N=4、每组r=4；Adam lr=5e-4、wd=0，无调度，单位缩放、无LoRA dropout，正则系数1e-3。Preserve和Diversify采用官方发布代码的L1矩阵乘积方向，并扩展到K和文本塔；所有层/投影/group的A/B分别按可见训练样本数聚合并广播。原论文为图像Q/V加分类头，本实现为双塔CLIP适配。额外参数量对照可手动使用`--alg fedavglora --lora_r 16`并指定独立输出目录；两者均为1.769M参数，但计算量和优化配方不同，该对照不列为独立主表方法。新增方法均开启详细记录、每10轮保存最新权重。公式差异、损失记录及用法见[PEGO实现说明](docs/CLIP_FedAvg_PEGO.md)。

CLIP PromptFL仅训练输入文本编码器前的16个通用Context Vectors，完整CLIP权重冻结并保持骨干eval模式。采用官方SGD lr=0.001、momentum=0.9、wd=5e-4；每客户端首个本地epoch以1e-5 warmup，然后按累计本地epoch做cosine，T_max=200×1，保留官方WARMUP_RECOUNT语义。可见客户端ctx等权平均、只广播ctx；COVIDXR按对应客户端类别重建固定文本后缀，保留learned ctx。四个入口开启完整记录并每10轮保存最新权重。依据、源码限制和日程适配见[PromptFL核对说明](docs/CLIP_PromptFL.md)。

VLM PromptFL-LLaVA†（`promptfl_vlm`）冻结CLIP、完整Projector和Mistral全部原始参数，仅学习LLM输入前的16个Soft Prompt，零均值Normal(std=0.02)初始化。按官方SGD lr=1e-3、momentum=0.9、wd=5e-4，无梯度裁剪；每客户端第1个epoch使用1e-5 warmup，之后逐epoch cosine，T=200，保留warmup后重启时钟语义。Prompt等权聚合；客户端优化器、调度与RNG状态保存恢复，旧AdamW配方checkpoint不兼容。冻结基座BF16、Prompt主参数与SGD状态FP32，Prompt在前向可微转换为BF16；只启用Mistral激活重算调度，冻结层保持eval。训练/生成共用Prompt，无私有参数，广播后G=P。200轮/1本地epoch/batch16及验证选模协议不变；来源、混合精度通信量、生成验证和集中式CLIP到联邦VQA的适配说明见[VLM PromptFL](docs/VLM_PromptFL.md)。

VLM FedPGP-LLaVA†（`fedpgp_vlm`）同样冻结CLIP、完整Projector和Mistral全部原始参数。图像tokens后插入16个输入Prompt，P_k=P_G+U_kV_k，私有rank=4；只对P_G按可见训练问答数聚合、广播，U/V保留客户端，G/U只用P_G，P用广播后的P_G+本地U/V。按官方入口默认值及PLOT/vit_b16配置：SGD lr=1e-3、momentum=0.9、wd=5e-4、mu=1、temp=0.5；无warmup、gamma=1等价常数lr。任务为回答CE，保留官方正负对比配对，表征改为回答前最后一个LLM输入token的hidden state，参考为无Soft Prompt冻结模型；该表征映射属于VQA适配。基座BF16、Prompt和SGD主状态FP32；私有参数计入Params但不计入传输，只传P_G，checkpoint包含独立客户端状态。用户图片的Projector全训练与文字约束冲突，本实现采用文字中的冻结Projector。默认值与示例脚本差异、评估和成本说明见[VLM FedPGP](docs/VLM_FedPGP.md)。

CLIP FedPGP的文本输入Context为σ+UV：按可见客户端训练样本量n_i/Σn_j聚合、下发σ，U/V留在各客户端，留出客户端完全不参与聚合。G/U使用仅含σ的全局Prompt，P使用广播后σ及本地U/V。COVIDXR按客户端类别及顺序重建Prompt后缀、固定参考文本和attention mask；服务器评估结束后恢复原类别。冻结图像塔、文本塔和投影始终保持eval模式，梯度仍通过文本编码器传向σ/U/V。修正前的checkpoint不能自动续训为本版本；样本数与聚合权重也参与恢复校验。既有bottleneck=4、SGD恒定lr=0.001等超参数保持不变。

CLIP TRIP（`tripclip`）：默认4个文本Prompt专家、每个4个Context token，与当前PromptFL的16个token保持相同可训练参数量；可通过`TRIP_EXPERTS=8 TRIP_N_CTX=32`选择官方脚本预算。冻结完整CLIP，只训练专家；读取冻结视觉Transformer的CLS及patch token，以容量约束聚类、固定正交键和Hungarian匹配得到逐图Prompt权重。训练/推理容量系数1/2，60模板零样本教师软交叉熵系数1；官方AdamW lr=5e-4、betas=(0.9,0.98)、eps=1e-7、wd=0.01，每轮重建优化器，lr乘0.8，无实际warmup。按可见训练样本数逐专家聚合，只传专家参数。G/P/U采用实际广播的全局专家，使用BACC；官方脚本附加的历史平均模型不替代本协议全局模型。所有划分采用固定CLIP预处理，留出图像独立路由，不做跨图/跨域拟合。完整来源、记录与适配见[TRIP说明](docs/CLIP_TRIP.md)。

CLIP FedCLIP按PersonalizedFL官方`fedclip/methods/fed_at_clip.py`（commit `441670edb574`）校正训练目标与Adam生命周期：每张图像取其类别文本，保留重复类别，构成B×B图文相似度矩阵，训练loss为图到文/文到图两方向对角交叉熵的平均；跳过B=1的batch。训练loss按实际参与更新的batch平均，全部跳过时记0且不更新；验证/测试仍用类别交叉熵和BACC，因此训练loss与评估loss并非同一目标。Adam默认lr=5e-5、betas=(0.9,0.98)、eps=1e-6、wd=0.2，无调度，每通信轮重置，轮内本地epoch共用状态。直接指定`--alg fedclip`默认使用`biomedclip_fedclip`，显式超参数覆盖会记录在配置中。冻结文本特征在eval+no_grad下缓存，视觉骨干保持eval，仅训练输出特征的Linear→Tanh→Linear→Softmax门控Adapter。固定文本统一采用`This is a dermoscopic image of {class_name}.`模板、医学图像增强及可见客户端等权聚合；后者匹配官方发布代码，但与论文公式9的样本加权不同。保存每个客户端的优化器所属轮次；新增训练配置指纹，旧分类loss/随机文本缓存checkpoint不能自动续训为新版。上述设置不代表在医学数据集上已调参至最优。

CLIP FedMedCLIP主入口`fedmedclip`采用完整masked FAM、私有masked MLP与三项联合目标：B×B双向图文对比CE + 私有分类CE + 0.04×双向类别KL（T=2，双向等权）。AdamW采用官方代码默认FAM lr=5e-4、MLP lr=1e-4、betas=(0.9,0.98)、eps=1e-6、wd=0.02，每轮重建且两组lr逐轮乘0.97。仅可见客户端FAM等权聚合，以FP16+zlib编码上下行；阈值完整参与训练、聚合和传输。G/U用服务器FAM，P用广播后FAM与私有MLP的标准熵融合。旧兼容别名和FAM-only消融入口已归档；旧checkpoint不兼容。可学习掩码梯度、标准熵及通信解码模板包含明确修正，论文与代码差异、预处理和复现依据见[FedMedCLIP说明](docs/CLIP_FedMedCLIP.md)。四个入口开启详细记录、每10轮保存最新checkpoint。

CLIP Selective Layer FT（兼容标识 `lastkblocks`）采用官方 `pro` 的客户端梯度评分与服务器联合选层，只允许更新视觉 Transformer Blocks 原始参数，包含块内 LayerNorm；文本侧、Patch Embedding、最终视觉投影及其余块外参数冻结，类别文本固定。SGD lr=0.01、momentum=0、wd=0，无衰减；每客户端预算1块、每轮重新选层，λ=10来自论文DomainNet设置（官方裸CLI默认λ=0），默认全本地训练batch探测。按每层参与选择的可见客户端训练样本数加权聚合，并将变化层并集广播给所有可见客户端，因此广播后G=P。显存与耗时包含额外梯度探测；通信包含层参数上下行、FP32分数上传和int64索引下发。保留本协议200轮×1优化epoch×batch32，四个入口详细记录、每10轮保存最新权重。官方代码缺陷修正、论文/代码目标差异与迁移范围见[Selective Layer FT说明](docs/CLIP_Selective_Layer_FT.md)，历史固定末尾层结果不能作为新版结果。

CLIP 按客户端做 n 折留一域实验，最终报告各折均值及标准差。VLM 固定 SLAKE 六个可见客户端，采用 `slake_image_disjoint_en_anchor_v1`：以锁定源版本的英文图像归属为锚点，将同图全部中英文问答归入同一 train/validation/test 集合。原始双语源划分存在跨语言图像重叠，不能继续直接合并使用。固定清单、来源、检查和恢复边界见 [SLAKE划分说明](docs/SLAKE_SPLIT.md)。VQA-RAD 的 train+test 合并作为唯一泛化评估集，不参与训练、调参或选模。VLM 不做六折留一域。

SAM 在 Fundus 四个客户端（0 REFUGE、1 ORIGA、2 G1020、3 Drishti-GS1）上做4折留一域实验，最终报告各折均值及标准差。当前统一使用本项目固定图像级70%/10%/20%清单：REFUGE 840/120/240、ORIGA 455/65/130、G1020 714/102/204、Drishti-GS1 71/10/20，合计2080/297/594。每客户端按空/非空OC及非空OC面积比例分层，划分seed固定0，全部方法、训练seed及留一折复用。留出客户端全部图像只用于U。协议`fundus_image_stratified_70_10_20_v1`和实际成员SHA256进入checkpoint指纹，旧80/10/10断点不兼容；默认新结果目录为`result/SAM/full_od_oc_70_10_20/<方法>/`。共享原始数据与fold0清单保持不变。本地没有患者映射，尤其G1020存在同患者多图，因此本协议不宣称患者隔离。当前标签协议为fundus_full_od_oc_v1：公共加载器将源盘缘/OC转换为完整OD=通道0 OR 通道1、OC=通道1，所有方法的训练、验证、测试和U使用相同目标；有效标签协议独立进入checkpoint指纹，旧盘缘任务断点和结果不能混用。预测仍独立阈值化，不做并集后处理；损失配方和空OC约定保持原规则。标签定义、文献依据和全量验证见[SAM标签任务](docs/SAM_FULL_OD_OC.md)。清单、核查和复现命令见[SAM数据划分说明](docs/SAM_FUNDUS_SPLIT.md)。

SAM 全部方法统一零提示（SAM 协议 v2，`sam_fundus_loo_v2`）：训练、验证、测试都以 points=None、boxes=None、masks=None 调用原始 prompt encoder，不输入固定 (0,0) 点，也不从标签生成框。此时稀疏提示序列为空，稠密提示为预训练的 no_mask_embed（不置零），位置编码保持原样；整个 prompt encoder 冻结（含 no_mask_embed、not_a_point_embed 和点类型嵌入）。官方实现在三者均为 None 时按 batch=1 返回，实现中把稀疏、稠密提示显式扩展到实际 batch，由 MedSAM 版 mask decoder 逐图对应，不为凑 batch 加假点。IoU 预测头不参与损失，所有方法统一冻结，不计入 Params 和通信。Prompt 微调方法新增的可学习 token 与上述原始 prompt encoder 无关，只由 Prompt 方法训练。v1 使用固定 (0,0) 点，其结果已删除，v1 checkpoint 不可续训。

SAM FedAvg 全参数基线（`fedavg_sam`）使用原版 SAM ViT-B（`sam_vit_b_01ec64.pth`），按 MedSAM 训练 image encoder 与 mask decoder，冻结 prompt encoder 和 IoU 预测头。4个mask token的256×256低分辨率掩码经1×1卷积输出OD/OC两类logits。采用 MedSAM 配方：AdamW lr=1e-4、wd=0.01，无调度，损失为平方分母soft Dice+BCE；每客户端每轮新建优化器。全部可训练参数按可见客户端训练图像数加权聚合（参考代码 shaoxiongji/federated-learning 为等权），无私有参数，P=G。Dice 按 logit>0 二值化，预测与标签均为空记1；每客户端先对图像平均，再对两类平均。Params 分母为原版完整 SAM 的参数量（93,735,472，不含输出头），记作93.6M(99.85%)。通信按FP32张量统计，汇总表同时给出累计到最佳轮和到停止轮的通信量。与 MedSAM 的GT框提示、1024分辨率输出等差异见[SAM FedAvg 说明](docs/SAM_FedAvg.md)。

SAM FedAvg + LoRA（`fedavglora_sam`）冻结 SAM 三个组件，按 CellSeg1 在图像编码器每个 qkv 的 q、v 部分（等价于 loralib `MergedLinear(enable_lora=[True, False, True])`）及掩码解码器 7 处注意力的 q_proj、v_proj 上加 LoRA，另训练两类输出头。r=16 为用户指定，其余按 microsoft/LoRA 官方 RoBERTa-base GLUE 配置：α=16（α/r 缩放，LoRA 论文把 α 视为与 r 无关的常数），无 LoRA dropout；AdamW betas=(0.9,0.999)、eps=1e-8、lr=5e-4、wd=0.1（bias 不衰减），6% 线性 warmup 后线性衰减，梯度全局范数裁剪 1.0。学习率日程按客户端累计本地步数计算，总步数为 200 轮×每轮本地步数。每客户端每轮新建优化器；A、B 与输出头分别按可见客户端训练样本数加权聚合并广播，P=G。评估时不把 LoRA 合并进冻结权重。可训练 684,042 个参数，记作 0.7M(0.73%)。来源与适配见[SAM FedAvg+LoRA 说明](docs/SAM_FedAvg_LoRA.md)。

SAM FedSA-LoRA-SAM†（`fedsalora_sam`）的 LoRA 位置与 FedAvg + LoRA 相同，r=16。按官方 GLUE 配置 `local_param: ['lora_B', 'classifier']`：只有 A 按可见客户端训练样本数加权聚合并广播，B 与两类输出头（对应 classifier）留在各客户端。α=16（α/r），LoRA dropout=0.05，q、v 分别采样。优化器为 SGD lr=0.02、momentum=0、wd=0，每轮新建，无调度、无梯度裁剪。P 用广播的 A 加本地 B 与输出头。原方法没有全局模型，服务器上也没有 B；G/U 用构造的全局模型：A 加各可见客户端 B 与输出头的直接平均（算术平均，不按样本数加权），与 CLIP/VLM 一致。每次评估前各客户端上传一次 B 与输出头，计入通信，平均后的 B 不下发覆盖客户端。训练通信每轮只含 A。半精度、每轮 10 个 batch 的官方预算改为本协议的 FP32、每轮 1 epoch。来源与适配见[SAM FedSA-LoRA 说明](docs/SAM_FedSA_LoRA.md)。

SAM FedAvg + PEGO-SAM†（`fedpego_sam`）的位置与 FedAvg + LoRA 相同（共 38 个投影），每个投影放 N=4 个秩 r=4 的 LoRA（用户指定，亦为官方 run.sh 多数数据集的取值），总秩 16，可训练参数量同为 684,042，即 0.7M(0.73%)。按官方 JudgingH/PEGO（commit fb8700b）：各 A 独立 kaiming 初始化、B 置零，前向 `W + Σ_g B_g A_g`，不缩放、无 dropout；训练目标为 Dice+BCE 加 λ=1e-3 乘以全部投影的 Preserve `Σ_g||W (B_gA_g)^T||_1` 与 Diversify `Σ_(g<h)||(B_gA_g)(B_hA_h)^T||_1` 之和（逐元素 L1，不归一化，转置方向按官方代码，与论文公式的写法不同）；Adam lr=5e-4、betas=(0.9,0.999)、eps=1e-8、wd=0，无调度、无梯度裁剪。官方只在 ViT 的 q、v 上加 LoRA 与正则，这里解码器的 14 个投影同样计正则。每客户端每轮新建优化器（CLIP/VLM 的 PEGO 跨轮保留 Adam 状态；本 SAM PEGO 实现每轮新建）；每层、每个投影、每组的 A 和 B 分别按可见客户端训练样本数加权平均后下发，输出头同样聚合，没有私有参数，P=G。`*_rounds.jsonl` 另记分割损失、Preserve、Diversify 和加权正则的步均值。来源与适配见[SAM FedAvg + PEGO 说明](docs/SAM_FedAvg_PEGO.md)。

SAM FedVPT-SAM†（`fedvpt_sam`）是 Prompt 范式的全局基线：FedAvg + VPT（ECCV 2022，官方仓库 KMnP/vpt commit 4410440），prompt 位置按 PTSAM。冻结 SAM 三个组件；图像编码器 12 层各有一组 8×768 prompt（VPT-deep），在该层输入端与图像 token 一起经过 norm1 和冻结 qkv，同层各窗口共享这组 prompt，相对位置偏置对 prompt 补 0（与 VPT 官方 Swin 实现一致）；掩码解码器输入 token 序列末尾接 8×256 prompt，保留输出 token 与 no_mask_embed。按官方配置：SGD lr=0.01（`BASE_LR` 默认值，不按 batch 缩放）、momentum=0.9、wd=1e-4（输出头 bias 不衰减），每轮（=本地 epoch）更新学习率：前 10 轮线性 warmup（第 1 轮为 0），之后余弦降到第 200 轮为 0；VPT-deep prompt dropout 0.1（论文），Xavier 均匀初始化，无梯度裁剪。官方 lr、wd、prompt 长度按数据集在验证集上搜索：lr、wd 取仓库默认值、未调参；每层 prompt 数是 Prompt 范式各方法统一的取值 8（用户定，来自 PTSAM），仓库默认为 5。每客户端每轮新建优化器；全部 prompt 与输出头按可见客户端训练样本数加权聚合，P=G。可训练 75,786 个参数，记作 0.076M(0.08%)（不足 0.1M 时 Params 保留三位小数）。来源与适配见[SAM FedVPT 说明](docs/SAM_FedVPT.md)。

SAM FedPGP-SAM†（`fedpgp_sam`）是 Prompt 范式的个性化方法：FedPGP（ICML 2024，官方仓库 TianyuCuiOvO/FedPGP commit d43045b），prompt 位置、数量与 FedVPT-SAM† 相同（编码器 12 层各 8×768、解码器输入端 8×256，SAM 三个组件冻结）。按官方 `PromptLearner`，每组 prompt 拆成共享的 sigma 与秩 4 的私有低秩项 U V（prompt = sigma + U V），三者独立 N(0, 0.02) 初始化；sigma 与两类输出头按可见客户端训练样本数加权聚合并广播，U、V 留在各客户端、不上传。损失按官方 `forward_backward`：个性化分支（sigma + U V）的 Dice+BCE 加 μ·CE([cos(h_0,h_G), cos(h_G,h_k)]/T, 0)，μ=1、T=0.5；h_0、h_G、h_k 分别为不加 prompt 的冻结 SAM、只用 sigma、用 sigma + U V 时解码器输出的 4 个 mask token 嵌入（展平，每张图一个向量；官方为三路类别文本特征）。两个可训练分支都反传梯度，实现中分两次反传以免同时保留两路计算图，梯度与一次联合反传相等。优化器按官方 PLOT 配置与 Dassl 默认值：SGD lr=1e-3、momentum=0.9、wd=5e-4，学习率不变（`single_step`、gamma=1），无 warmup、无梯度裁剪；每客户端每轮新建优化器。P 用广播的 sigma 加本客户端的 U、V；G、U 用只含 sigma 与输出头的全局模型，与本综述 CLIP、VLM 版 FedPGP 相同。可训练 114,090 个参数（含私有 U V 38,304），记作 0.1M(0.12%)；每轮训练通信只含 sigma 与输出头，与 FedVPT-SAM† 相同。`*_rounds.jsonl` 另记分割损失、对比项与两组余弦相似度的步均值。来源与适配见[SAM FedPGP 说明](docs/SAM_FedPGP.md)。

SAM TRIP-SAM†（`trip_sam`）是 Prompt 范式面向未见域泛化的方法：TRIP（arXiv:2504.21063，官方仓库 GongShuai8210/TRIP commit 7ddd1e5），prompt 位置与 FedVPT-SAM† 相同。每组 prompt 换成 4 个专家 × 每个 2 个 token（用户定；每组 8 个向量，与 FedVPT、FedPGP 的参数量相同），专家独立 N(0, 0.02) 初始化；每张图按无参数路由的权重把专家加权求和（论文式 (8)），每层插入 2 个 token，13 组 prompt 共用这组权重。路由按官方：不加 prompt 的冻结编码器最后一个 block 的 4096 个 token 做容量约束聚类（最多 100 次迭代，eta=1e-4，tol=1e-4），与由实验 seed 生成的固定正交键做 Hungarian 一对一匹配，权重为各簇保留 token 的占比；训练容量系数 1、评估 2。路由函数与 CLIP、VLM 版共用；路由与教师按图像内容指纹缓存，聚类在 GPU 上做。损失为 Dice+BCE 加 α·去偏项（α=1、T=1）：官方以零样本 CLIP 类别概率为软目标的交叉熵，SAM 上改为以不加 prompt 的冻结零提示 SAM 的 4 个掩码为教师，对学生的 4 个掩码逐像素做软目标 BCE（同一方向的 KL 加教师熵）。优化器按 train.sh 与官方入口：AdamW lr=5e-4、betas=(0.9,0.98)、eps=1e-7、wd=0.01，每客户端每轮新建，第 r 轮（从 0 起）学习率为 lr×0.8^r，不拉伸到 200 轮；官方的 warmup 参数未生效，无梯度裁剪。专家与输出头按可见客户端训练样本数加权聚合，P=G；不用官方另维护的 Beta 历史平均模型。可训练 75,786 个参数，记作 0.076M(0.08%)，每轮通信与 FedVPT-SAM† 相同；路由键为固定 buffer，不计入。`*_rounds.jsonl` 另记分割损失、去偏项与其中的 KL 部分。来源与适配见[SAM TRIP 说明](docs/SAM_TRIP.md)。

SAM FedAvg–AdapterSAM†（`fedavgadapter_sam`）采用编码器每块 2 个、掩码解码器每块 3 个瓶颈 Adapter，冻结原始 SAM，只训练 30 个 Adapter 和 OD/OC 输出头。零提示下以普通残差 Adapter 替代 Med-SA 的 HyP-Adpt；保留原 SAM 的窗口、归一化和 no_mask_embed 路径。依据本地 FedFMS commit ad32ae2：GELU，宽度 d/4（编码器192、解码器64），MLP 并行分支缩放0.5，nn.Linear 默认初始化；Adam lr=1e-4、betas=(0.9,0.999)、eps=1e-8、wd=0，无调度/裁剪，BCE 正类权重2。按源实现保留各客户端跨轮 Adam 状态，非活动状态存 CPU 并随断点恢复；无私有模型参数，全部 Adapter/输出头按可见训练图像数聚合广播，P=G。统一 FP32、batch4、200轮上限与现有选模早停；可训练 7,299,466 个参数，每轮三客户端上下行约167.07 MiB。来源、论文/源码差异、解码器适配及验证见 [SAM Adapter 说明](docs/SAM_FedAvg_Adapter.md)。

SAM Ditto–AdapterSAM†（`ditto_sam`）采用统一30个瓶颈Adapter与单通道H。上传分支每轮从全局参数开始，私有分支跨轮保留，均使用持久Adam和公共BCE、各1 epoch；私有目标加(lambda/2)Σ‖v_i−stopgrad(w_t)‖²，lambda默认1可配置。仅上传分支按训练图像数加权聚合；私有参数和两套Adam状态不广播覆盖。G/U用服务器全局模型、P用广播后的私有模型，P_val选模。无公共数据或服务器蒸馏。单套7,299,461，双分支14,598,922；分支计算成本单列。详见[Ditto说明](docs/SAM_Ditto_Adapter.md)。

SAM FedDG-GA–AdapterSAM†（`feddgga_sam`）共用 Adapter 的 2+3 布局，按 MediaBrain-SJTU/FedDG-GA commit 8d03a24 的 FedAvg+GA demo 复现。SGD lr=.001、momentum=.9、wd=5e-4，客户端动量跨轮保留；每本地 epoch 后 StepLR，在总 epoch 的80%处乘.1；统一1本地epoch/轮、batch4、非量化FP32。分类CE改成独立像素的无权重BCE，分类accuracy改成OD/OC平均Dice。初始三个客户端等权，每轮用各自本地模型与本轮聚合模型在同一可见 validation 上的 after−before Dice 差值，更新下一轮聚合权重；保留源码未中心化差值、max绝对值归一化、step_size=.2、内部除以3、clip[0,1]再归一化以及 `(r-1)` 线性衰减偏移。零gap保持旧权重，避免源码0/0。全部Adapter/输出头共享，广播后P=G；SGD动量是私有训练状态，不是私有模型参数。GA反馈每轮计算，但统一X选模与早停仍每5轮、patience8、minimum50；test/U不参与权重更新。Params7,299,466（7.79%），每轮通信167.07MiB；轮日志另记前后Dice、使用/下一轮权重、GA步长、反馈耗时和客户端lr。完整源码/论文差异见 [SAM FedDG-GA说明](docs/SAM_FedDG_GA_Adapter.md)。

SAM FedSAv2 是用户指定的独立重跑，结果写入 `result/SAM/FedSAv2/`。保留FedSA仅聚合A、B和输出头私有，优化配方完整对齐FedAvg+LoRA：AdamW lr=5e-4、wd=.1（bias不衰减）、dropout=0、6% warmup后线性衰减、梯度范数裁剪1，每客户端每轮新优化器，FP32/batch4。用户已选择G/U只临时平均B，并在每次评估时用所有可见validation上的宏平均Dice选出一个私有头，G/U统一使用；头不平均，B均值不回写私有状态，P始终使用自己的B/头。test/U不参与选头。主选模仍为X与5/8/50协议，额外保存最高P_val的 `_bestP.pth` 作辅助诊断。相对v1，训练配方及G/U头构造均改变，不能把结果差异单独归因于优化器。默认与启动器固定使用 `fedsa_global_head=val_select`，该配置进入指纹；详见 [FedSAv2说明](docs/SAM_FedSAv2.md)。

SAM FedAvg＋Late FT–SAM†（`fedavglateft_sam`）：固定训练图像编码器blocks[6:12]的全部原始参数、有效Mask Decoder及OD/OC输出头，冻结前6块、Prompt Encoder、Patch Embedding、块外位置嵌入、Neck及未参与分割损失的IoU预测头；零提示、非量化FP32、batch4。按Selective/FedFMS眼底配方使用Adam lr=1e-4、betas=(.9,.999)、eps=1e-8、wd=0、BCE正类权重2，无调度或裁剪；每客户端Adam状态跨轮保留并存CPU。按可见训练样本数精确加权聚合，P=G；共46,499,306个可训练参数（49.61%），每轮三个客户端通信1,115,983,344 bytes。训练范围和K进入配置与checkpoint校验；沿用X选轮及5/8/50协议。来源、配方差异和验证见[SAM Late FT说明](docs/SAM_FedAvg_LateFT.md)。



SAM 选模与早停：验证 X 只要严格高于此前最佳就立即单独保存最佳 checkpoint（`<方法>_unseen<k>_seed<s>.pth`），包括不足 min_delta 的新高。最佳轮可以落在第 5、15、25 等任意评估轮，不依赖每 10 轮覆盖的 `_last.pth`。早停计数只有在 X 超过早停基准 0.001 时才清零，计数单位是评估次数：每 5 轮评估、patience=8，即连续 8 次评估（约 40 轮）无有效提升，且已训满 50 轮才停。`_last.pth` 同时保存最佳模型状态，续训时据此恢复最佳 checkpoint。

Fed-ISIC2019：保留原始六个 `center` 客户端，按病灶ID与完全相同图像（编码字节／解码RGB哈希）的传递关联构造分组。先统一排除跨客户端的9个病灶组、26张图像；对照官方ISIC2019 GroundTruth后，无法消解的两个重复图像标签冲突对连接成一个病灶关联组，整体排除4张。其余同内容图像按最小image_id保留一张，去掉47个副本；同病灶的不同照片保留。清理后23,170张，按固定seed=0分为train/validation/test，合计16,219/2,317/4,634（70%/10%/20%）。各客户端达到按整数取整后的目标数量，在病灶完整和可行类别覆盖约束下尽量保持类别比例。只有1个独立组的类别进入train；2组进入train/test；至少3组覆盖全部三个集合。原始Parquet保持不变。

ISIC当前使用`dataset/fed-isic2019/splits/lesion_70_10_20_seed0_v2/`，所有方法、训练种子与六折留一实验复用。v2同时匹配图像数和独立病灶组数，平衡每类图像/组比例，并在每类内优化每组照片数的分布；所有客户端的图像数和组数均达到取整目标。v1清单保留供审计。留出客户端的全部清理后图像只用于U；可见客户端按清单训练、验证与测试。加载器校验原始文件与清单SHA256，禁止缺清单时回退到原始划分；协议`isic2019_lesion_content_70_10_20_v2`和成员SHA256进入checkpoint指纹，旧协议不能用于v2续训或结果复用。默认结果目录为`CLIP_v3/ISIC_lesion_70_10_20_v2/`。这是自定义病灶独立的联邦清理划分，不宣称复现原始FLamby划分、患者级隔离或完全排除近重复图像。数量、分配规则和复核命令见[ISIC清理划分说明](docs/ISIC2019_SPLIT.md)。六客户端中的C1/C2/C5来自维也纳同一机构的不同设备；U应称为未见客户端/采集域泛化，机构整体留出属于另一个补充协议，文献依据见[客户端协议说明](docs/ISIC2019_CLIENT_PROTOCOL.md)。

ISIC类别文本与官方GroundTruth核对后采用0=Melanoma、1=Melanocytic nevi，其余标签顺序不变；类别名称进入checkpoint配置指纹。ISIC FedAvg入口启用`--record_details`，记录实际优化器配置、源码快照、样本划分清单、逐轮本地loss及自动曲线，并在每个评估轮记录G/P/U/O和客户端明细；选模仍只用验证X。具体文件见实验输出目录README。

G：同一个当前全局模型在各可见客户端测试集的性能宏平均。P：聚合、广播后的各客户端模型在各自测试集的性能宏平均，保留方法定义的私有参数。没有私有参数的方法可能 P=G。U：当前全局模型在整个留出域的性能。O=(G+P+U)/3。

验证 X=(G_val+P_val)/2，只使用可见客户端的 validation。每个严格新高都保存最佳 checkpoint，包括不足 min_delta 的小幅新高。`early_stop_ref` 独立保存，只有 X > early_stop_ref + min_delta 时更新并清零未改善计数；其他评估均累加计数。实际轮数达到50且计数达到8时停止；patience 从第一次评估开始累计，最佳 checkpoint 可以在50轮之前。测试 G/P/U/O 不参与选轮。最佳值、早停基准和计数分别存储并恢复。

CLIP最新checkpoint由`--checkpoint_every`独立控制，训练入口默认每10轮，Camelyon17全部13种方法的启动配置也显式使用每10轮；正常结束或早停轮额外保存。验证仍默认每5轮，最佳checkpoint按验证X严格新高立即保存，不受最新checkpoint间隔限制。启用`--record_details`时，每轮每客户端的训练loss与耗时照常追加记录。保存间隔不改变训练预算和选模规则，也不改变checkpoint的训练配置兼容性。

VLM全部13种方法同样使用`--checkpoint_every 10`：每10轮覆盖保存最新`_last.pth`，正常结束或早停轮补存；与`--eval_every 5`相互独立。验证X严格创新高立即保存最佳`.pth`，每轮loss和方法训练记录继续写入。非验证轮的最新checkpoint保存当前训练状态、历史最佳分数及早停计数，不伪造当轮验证指标；修改保存间隔不改变训练配置指纹，兼容已有断点。

CAMELYON17-WILDS：五家医院内部按患者分组，以训练/验证/测试80%/10%/10%为软目标；患者完整性优先，不强求图像比例。准备工具逐图核查RGB内容SHA256，同院重复内容连接的患者整体分组，跨医院重复直接报错。固定清单由所有方法、种子和留一折复用，忽略原始WILDS的split字段。每折留出医院全部图像只用于U，可见医院以validation选模、test评价G/P。协议名和划分SHA256进入checkpoint指纹，旧划分不可续训；默认结果目录改为`CLIP_v3/Camelyon17_patient_80_10_10/`。患者和图像清单、实际比例及审计方法见[划分说明](docs/CAMELYON17_SPLIT.md)。这是自定义联邦划分，引用SiloBN的患者隔离原则，不宣称使用其原始FL-C17划分。

GDRBench：APTOS、DEEPDR、FGADR、IDRID、MESSIDOR、RLDR六域使用固定种子0、约70%/10%/20%的v2分组划分。DEEPDR、RLDR按患者分组，六域的文件/RGB完全相同图片与患者关联取传递闭包，同组完整分配；115组重复内容和全部已知患者均不跨集合。按用户要求保留全部11,357张图片和原标签，包括22组冲突标签，不对少数类别重采样或分层。官方未公开生成脚本，本项目分组随机规则属于适配，不声称全六域患者隔离或复刻官方算法。可见域用validation选模、test评价G/P，留出域全部图像只用于U。统一CLIP入口支持`--dataset gdr`，五级DR输出与眼底文本模板，协议`gdr_patient_content_70_10_20_v2`及成员/标签/内容身份进入checkpoint校验，加载器拒绝旧v1。默认结果目录`result/CLIP_GDR_70_10_20_v2/`。数量、来源证据、划分限制和使用方法见[GDR划分说明](docs/GDR_SPLIT.md)。

COVID-XR：只保留QU、GZ、UMontreal、RSNA四源，客户端ID依次为0–3。UMontreal按具名CSV字段读取，仅纳入正位X-ray，并明确区分COVID-19肺炎、其他肺炎和No Finding；RSNA保留原始三类。清单记录元数据排除、字节/RGB哈希及预设缩放/裁剪/镜像近重复候选。跨源匹配优先保留有患者记录的原始来源，排除QU侧匹配家族；多个原始来源之间重叠则整家族隔离。同源重复家族保留一张。各源重新按完整分组划分，80%/10%/10%为软目标，每类每集合至少两个分组；划分种子固定0，所有方法及训练seed复用。缺类客户端写入unassigned清单，整体协议不可正式训练。GZ患者组来自文件名前缀，UMontreal/RSNA来自元数据，QU缺少患者映射时不得声称严格患者隔离，默认入口拒绝启动。近重复筛查也不是没有漏检的证明。U只使用留出源清单中保留的全部图像。协议和成员SHA256进入checkpoint校验，旧五源结果不可续训；新目录`CLIP_v3/COVIDXR_four_sources_audited/`。详细规则与审计结果见[四源清理说明](docs/COVIDXR_SPLIT.md)。

| 效率字段 | 口径 |
|---|---|
| Best Round | 验证 X 严格最大 checkpoint 的通信轮数，平局保留较早轮 |
| Actual Rounds | 实际完成的训练通信轮数，包括最佳轮之后为判断早停而执行的轮次 |
| Trainable Params (M / % of full BiomedCLIP) | 客户端可训练参数，包括共享、私有和新增模块；百分比分母固定为加载原始完整双塔 BiomedCLIP 时的参数总量，不包含后来插入的模块。主表用可见客户端均值，结果文件另存各客户端值和实际驻留参数量 |
| Comm. through stop | 全部可见客户端上下行字节数，累计到实际停止轮。默认按张量 numel × element_size 估算；FedMedCLIP按实际FP16+zlib编码包长度统计，含字段元数据和压缩开销。包括训练交换、Selective Layer FT的选层分数/索引及下述FedSA评估的B上传；排除初始化骨干分发、集中模拟评估分发、指标标量、网络协议开销，默认张量估算还排除序列化开销；不是实测网络流量 |
| Training Memory (client max) | 截至停止轮，各客户端训练阶段 PyTorch 峰值已分配显存的最大值；CLIP扣除同进程其他常驻模型。不是 reserved 显存或 nvidia-smi 总占用；评估和生成峰值未纳入 |

最佳 checkpoint 内仍保存当时的效率快照；最终结果文件和汇总主表使用实际停止时的通信和训练显存快照。VLM 参数百分比分母仍为该 VLM 实例的完整模型参数量；“完整双塔 BiomedCLIP”统一参考分母仅用于 CLIP 表。SAM 参数百分比分母为原版完整 SAM ViT-B 的参数量；SAM 汇总表另列累计到最佳轮的通信量（Comm. to best），对应“达到该性能所需的通信量”。

SLAKE沿用现有六组部位/模态规则，排除未覆盖的 Lung+MRI 共4张独立图像、79条问答（英文40、中文39），排除清单完整保留。新图像级协议的 train/validation/test 分别为447/96/95张图、9735/2103/2111条问答，两两图像交集均为0。旧协议9773/2091/2085条问答的结果仅属历史记录，不能与修正后结果混用；划分指纹进入checkpoint兼容性检查，所有新实验应使用独立输出目录。

FedSA-LoRA：训练聚合 A（VLM还包括connector），客户端保留各自 B。每次完整评估开始时，仅收集可见客户端的 B 一次，形成服务器平均 B，并供该次 G 验证及必要的 G/U 测试复用。每次收集计入上传量；B 不广播覆盖客户端的私有 B。此协议中 B 会为评估上传，不能宣称 B 从不离开客户端。CLIP 留出客户端的 B 不参与平均或通信计数。

CLIP FedSPU对原始视觉Blocks进行随机神经元端点选择，默认p=.5；未选坐标保留客户端历史。每轮1 epoch，使用活动坐标AdamW，原始模型完整前向。聚合按活跃贡献者的训练图像数加权，无贡献者的服务器坐标保留；下一轮部分下载提前至本轮末，之后评估P。当前双骨干设置、约21.29M活动参数与85.05M候选参数的区别，以及索引/状态成本见[FedSPU说明](docs/CLIP_FedSPU.md)。Selective Layer FT和CLIP-AST的额外探测/选择阶段仍分别计费。

FedAvg＋SPIDER-CLIP（`spiderclip`）是当前CLIP Selective默认U方法：全部12个视觉Block、192个原始张量、85,054,464个视觉候选参数，另训练共享Linear。每步按预训练权重及客户端累计梯度的重要性回退视觉参数；分类头不回退。全部可训练参数样本数加权FedAvg并广播，P=G、G_val选型。AdamW为lr=6e-5、eps=1e-8、wd=.1；每客户端一、二阶矩及step、累计梯度独立跨轮保留并恢复、不聚合。Params/通信计密集视觉候选和分类头，掩码统计与锚点内存另列。详见[SPIDER适配](docs/CLIP_SPIDER.md)。

CLIP-AST（`clipast`）保留显式入口：当前`main_clip.py`仅使用视觉12个Block，每层选6/16个张量，文本冻结；公共CE＋图像L1＋预测KL，文本一致性为0。额外1 epoch搜索后恢复预训练候选，再开始正式FedAvg。完整当前配方见[统一Selective框架](docs/CLIP_UNIFIED_SELECTIVE.md)。[历史CLIP-AST说明](docs/CLIP_FedAvg_AST.md)中的双塔选择属于旧入口，不作为当前统一实验配置。

当前模型启动入口为`run_biomedclip_benchmark.sh`、`run_openai_clip_benchmark.sh`、`run_llava_med_benchmark.sh`、`run_llava_next_benchmark.sh`、`run_sam_benchmark.sh`、`run_medsam_benchmark.sh`。两个CLIP入口分别固定BiomedCLIP和OpenAI CLIP，接口均为`bash 脚本 GPU_IDS [all|lora|full_lora|prompt|adapter|selective|方法名] [all|0..5] [额外选项]`。默认运行Fed-ISIC2019的13方法×6折＝78项实验；全参固定基础lr=0.00001，LoRA及默认Adapter三方法固定基础lr=0.001，默认Prompt三方法固定基础lr=0.0006，上述方法统一weight_decay=0.1、每折单档，其余方法每折0.3×/1×/3×参考学习率搜索，共114次训练；只用可见validation选型。共用`tools/clip/run_clip_benchmark.sh`与`tools/clip/run_clip_unified.py`，按各范式统一配置运行FP32、batch32、每轮验证和200/50/40预算。可用`CLIP_UNIFIED_PYTHON`、`CLIP_UNIFIED_DATA_ROOT`、`CLIP_UNIFIED_ASSETS`、`CLIP_UNIFIED_SAVE_DIR`及`--seed`覆盖环境和路径；结果为`result/CLIP/<骨干>/<方法>/unseenN_seedS/`。`CLIP_PLAN_ONLY=1`只打印计划。旧ISIC配方入口移至`tools/clip/run_isic_legacy_benchmark.sh`，与当前两个模型入口分开。

VLM当前仅有两个shell实验入口：`run_llava_med_benchmark.sh`与`run_llava_next_benchmark.sh`。接口均为`GPU_ID [all|full|full_lora|lora|prompt|adapter|selective|方法名] [all|0..3] [额外选项]`，骨干固定；默认all运行全参数及四范式共13方法，每骨干四折单档参考LR=1e-4，共52次训练，默认关闭学习率搜索。单GPU串行客户端，两个模型队列可在不同GPU同时运行；`--plan_only`或`VLM_PLAN_ONLY=1`仅打印计划。`VLM_PYTHON`、`VLM_DATA_ROOT`、`VLM_ASSETS`、`VLM_SAVE_DIR`、`VLM_SEED`可配置；按各范式当前v3协议执行。旧分散shell与队列删除，内部训练实现与已有结果保留。见[启动说明](docs/VLM_LAUNCHERS.md)。SAM-B统一入口为`run_sam_benchmark.sh`，MedSAM统一入口为`run_medsam_benchmark.sh`，共用`tools/sam/run_sam_benchmark.sh`的任务配置与调度。接口为`bash 脚本 GPU_IDS [all|lora|full_lora|prompt|adapter|selective|方法名] [all|0..6]`；默认Nuclei七域、unified配方，每骨干13方法×7折＝91项。骨干由脚本固定；共享`SAM_PYTHON`、`SAM_DATA_ROOT`、`SAM_SPLIT_DIR`、`SAM_SAVE_DIR`、`SAM_SEED`配置，SAM和MedSAM权重分别使用`SAM_CHECKPOINT`与`MEDSAM_CHECKPOINT`。默认结果为`result/SAM/nuclei_70_10_20/sam_unified_mask0_adamw_cosine_v4/{sam,medsam}/<方法>/`，各骨干汇总至自身`results.md`；`SAM_PLAN_ONLY=1`只输出计划。各脚本默认启用兼容checkpoint恢复，重复调用同一命令即可续训。Slurm直接用`sbatch`加本集群资源选项提交相应脚本。`--help` 可查看方法清单，不会启动训练。

VLM当前v4评分：Open采用LLaVA-Med原版词Recall；Closed先小写并按原版normalize_word规范化，再判断非空参考答案是否为预测子串，适用于全部Closed答案；All按Open/Closed题数加权。G/P仍在客户端内计分后等权平均；G/U角色按G_val、P角色按P_val的All选模。规则与版本隔离见[评分协议](docs/VLM_EVALUATION.md)。
