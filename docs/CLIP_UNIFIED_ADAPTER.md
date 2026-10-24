# CLIP双骨干Adapter统一框架

活动Adapter方法仅保留FedCLIP（G）、FedMedCLIP（P）、FedCLIP＋GA†（U）。
三者均已接入`main_clip.py`中的BiomedCLIP与OpenAI CLIP ViT-B/16。
旧CLIP-Adapter算法、模型类、CLI参数、测试及启动项已移出活动代码；
移除前源码见`archive/retired_clip_adapter_20261023/`，历史结果和参考资料保持可追溯。

## 公共Adapter配置

| 项目 | 配置 |
|---|---|
| 原始参数 | 冻结两塔、原生Embedding、归一化、图文投影和logit_scale；骨干始终eval |
| 适配位置 | 原生512维视觉输出；学习通道门控，与原视觉特征逐元素相乘后L2归一化 |
| 分类 | 共享分支使用固定8类文本的归一化余弦相似度与各骨干exp(logit_scale)；无新增公共分类头 |
| 文本 | 公共模板`This is a dermoscopic image of {class_name}.`；冻结、确定的文本特征可缓存 |
| 初始化 | 保留各模块的Linear/MaskedLinear初始化；同客户端和双骨干配对复制新增模块初值；FedCLIP与GA使用完全相同的FAM初值 |
| 精度 | 参数、计算、梯度和AdamW矩均FP32，关闭AMP/TF32；FedMedCLIP另保留原方法的通信编码 |
| 优化 | AdamW，参考lr=1e-4，betas=(.9,.999)，eps=1e-8，weight_decay=0；各可训练分支同基础学习率 |
| 生命周期与日程 | 每客户端独立、跨轮保留状态；首个本地epoch固定lr=1e-5，之后按实际优化步余弦衰减至0；无裁剪、无额外dropout |
| 数据与批次 | 已清理的Fed-ISIC2019六客户端7:1:2；公共224²缩放、CLIP归一化和训练增强；batch32、自然类别分布 |
| 对比集合 | 当前客户端当前实际前向batch的B×B图文配对；重复类别文本保留，对角位置为正例；无跨客户端负例/历史队列 |
| 尾批 | B≥2照常训练，B=1跳过并记录；不推进该批的Adam或学习率计数；聚合样本数仍来自固定train清单 |
| 选模 | FedCLIP/GA使用G_val，FedMedCLIP使用P_val；仅可见validation。200轮上限、每轮验证、最低50轮、patience40、min_delta=.001仅控制停止计数 |
| 调参 | 参考LR的1×/.3×/3×：1e-4/3e-5/3e-4；选择配置和轮次之后才执行最终G/P/U/O测试 |

保持各方法原生目标：FedCLIP/GA用对称batch图文CE；FedMedCLIP额外使用私有分类CE及双向类别蒸馏。
没有给FedCLIP额外添加八类监督CE来替代原对比损失。

## 方法机制

| 方法 | 模块 | 聚合与评估 |
|---|---|---|
| FedCLIP | Linear(512,512)→Tanh→Linear(512,512)→Softmax；含bias | 按训练样本数加权聚合门控模块；G/P/U共用广播模型，P=G |
| FedMedCLIP | 共享masked FAM＋私有4层masked MLP；私有BN | 保留可见客户端等权FAM聚合；私有MLP参数、阈值、BN统计留在各客户端；G/U用共享分支，P用熵加权融合 |
| FedCLIP＋GA† | 与FedCLIP同一结构和本地目标 | 使用GA动态权重代替固定样本权重；等权初始化，每轮根据源validation反馈更新下一轮权重；P=G |

FedMedCLIP目标为`Lcontrast + Lprivate_CE + .04×Lmutual`。
Lmutual保留按batch轴softmax、T=2、双方向等权KL，两分支均反传；私有融合保留FAM的100倍尺度及标准Shannon熵。
沿用已声明的有界STE修正：前向阈值为0.01，反向仅在abs(score)≤1内传递；评估不修改掩码阈值。
具体原论文/源码差异见[FedMedCLIP说明](CLIP_FedMedCLIP.md)。

FedMedCLIP保留FP16＋zlib通信载荷，包含权重、bias和阈值；服务器解码为FP32聚合，
下发再次编码，服务器及客户端均加载同一解码结果。模型计算与持久AdamW状态均为FP32。
统计实际编码包字节；FedCLIP/GA统计FP32共享张量字节。私有MLP/BN不上传。

| 方法 | 共享可训练参数 | 每客户端私有可训练参数 | 每客户端总计 |
|---|---:|---:|---:|
| FedCLIP | 525,312 | 0 | 525,312 |
| FedMedCLIP | 526,336 | 796,688 | 1,323,024 |
| FedCLIP＋GA† | 525,312 | 0 | 525,312 |

两个骨干均输出512维，因此这里绝对参数数目相同；百分比的分母分别使用各自完整骨干参数量。
不把FedMedCLIP私有分类器、BN状态或通信压缩成本隐去。
结果另记录显式保存的辅助张量及字节数：`fixed_auxiliary_state`为冻结参考特征等，
`private_auxiliary_state_per_client`为各客户端私有BN状态；实际FedMedCLIP每客户端BN状态为12,312字节。
这些不进入可训练Params，派生缓存仍包含在实测显存中。

## GA采用的公开实现

论文：[Federated Domain Generalization With Generalization Adjustment, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Zhang_Federated_Domain_Generalization_With_Generalization_Adjustment_CVPR_2023_paper.html)。
本地[指定PDF](../archive/reference/SAM/thesis/Adapter/FedDG-GA–AdapterSAM†.pdf)与
[官方源码](https://github.com/MediaBrain-SJTU/FedDG-GA)（本地commit `8d03a24a2af2155dc0b8978afacfdb659146bf62`）均已核对。
主要依据`utils/weight_adjust.py`及`algorithms/fedavg/train_pacs_GA.py`的FedAvg+GA入口。

每轮执行：本地训练→各客户端聚合前validation BACC→按本轮权重聚合/广播→
各客户端聚合后validation BACC→调整下一轮权重。聚合后的验证结果同时用于常规G_val选模，避免重复后验验证。
GA从不读取可见test或留出客户端数据；validation同时承担算法反馈和选模，需在论文实验协议中明确。

记`gap_i = after_BACC_i - before_BACC_i`，采用公开代码的accuracy分支：

```text
w'_i = clip(w_i - gap_i / max_j(abs(gap_j)) × step / M, 0, 1)
w_next = w' / sum(w')
```

默认base_step=.2；保留发布入口的零基轮次公式`step=.2-(round_index-1)×.2/R`，
总轮数严格采用本项目预算。当前每折M=5，把源码固定的1/3推广为1/M，初始权重为1/M。
所有gap为0或裁剪后总质量为0时保留前一有效权重，修复源码的除零问题。
权重为0的源客户端继续本地训练与反馈，以允许后续恢复其聚合权重。

**论文Eq.(3)对gap作均值中心化，而所给发布代码不中心化，并有额外1/3缩放。这里明确复现发布代码分支，
不把它表述为逐字实现论文Eq.(3)。** accuracy改为BACC、3个源域推广为当前M个源客户端及模型/任务迁移均标记为†适配。

`ga_feedback.jsonl`逐轮记录聚合前/后BACC、gap、weights_used、step和weights_next。
Checkpoint保留共享参数、下一轮动态权重、全部客户端AdamW、随机/数据状态及最佳/停止状态；
只有反馈完成的完整通信轮才允许保存。GA额外validation计入耗时，单列`ga_feedback_seconds`；
每个源客户端上传聚合前/后两个BACC标量，以两个float64保留未四舍五入的度量，
每客户端每轮16字节，当前五客户端合计80字节；计入`evaluation_upload_bytes`和总Comm，
另列`ga_feedback_upload_bytes`作分项，计算总量时不重复相加。不额外下发权重标量，服务器用新权重聚合下一轮参数。
模型/优化器仍为FP32；反馈标量编码不改变模型计算精度。共同传输头开销不计入。

## 运行

```bash
source tools/clip/activate_clip_unified_env.sh
# 两入口各18个折实验/54次LR训练，合计36/108；仅列计划
CLIP_PLAN_ONLY=1 bash run_biomedclip_benchmark.sh 0,1 adapter all
CLIP_PLAN_ONLY=1 bash run_openai_clip_benchmark.sh 2,3 adapter all
# 单折GA实验
python main_clip.py --alg fedclipga --backbone biomedclip --unseen 0 --search --resume
# 单骨干计划
CLIP_PLAN_ONLY=1 bash run_openai_clip_benchmark.sh 0 fedclipga all
```

结果目录：`result/CLIP/<backbone>/{fedclip,fedmedclip,fedclipga}/unseenN_seed0/`。
旧`main_leave_one_out.py`和`tools/clip/run_isic_legacy_benchmark.sh`中的Adapter槽位也已替换为这三个方法；
旧入口保留其历史优化/评估配方，当前双骨干正式协议使用上述新入口。
旧数据集的GA入口使用FP32、原FedCLIP本地Adam和相同GA权重更新，支持状态恢复与反馈记录。

本次仅实现、清理和验证，未提交正式训练。
当前设置与成本核查见[统一要求复核](audits/clip_prompt_adapter_requirements_20261023.json)，
真实模型的短程训练证据见[Adapter审计](audits/clip_unified_adapter_validation_20261023.json)。
