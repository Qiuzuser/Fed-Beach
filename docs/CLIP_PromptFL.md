# CLIP PromptFL：冻结范围、官方训练配方与联邦适配

> 当前ISIC双骨干FP32版本见[统一Prompt框架](CLIP_UNIFIED_PROMPT.md)：保留等权聚合，使用统一AdamW和16个有效token。本文件保留历史入口及原方法配方的依据。

2026-09-23核对。原实现的微调位置正确：只学习输入文本Transformer前的Context Vectors，图像塔、文本塔、投影和logit scale全部冻结；没有视觉Prompt、LoRA或可训练分类头。原SGD的lr=0.001、momentum=0.9、weight_decay=5e-4也正确。

本次修正官方warmup/cosine缺失、训练增强不一致、COVIDXR客户端类别变化没有更新Prompt后缀的问题；聚合现在严格限定为ctx，并排除留出模型。冻结骨干保持eval模式，仍允许梯度穿过文本编码器到ctx。官方等权聚合口径保留。

## 官方依据

- [PromptFL论文](/data/zlh/thesis/CLIP/PromptFL.pdf)：训练可共享的连续Prompt，CLIP负责图文相似度分类；实验部分写明SGD、lr=0.001。
- [官方仓库](https://github.com/PEILab-Federated-Learning/PromptFL)，本地版本`da401e7896d2df5e4a794a58f37d108c5d05237b`，核对时工作树干净。
- [PromptLearner与CustomCLIP](/data/zlh/code/CLIP/PromptFL/trainers/promptfl.py:76)：通用Context、Normal(std=0.02)初始化、类别词在Context之后；只把PromptLearner交给优化器。官方也提供CSC和front/middle变体，本benchmark选择README中的N_CTX=16、CSC=False、end配置。
- [ViT-B/16配置](/data/zlh/code/CLIP/PromptFL/configs/trainers/CoOp/vit_b16_ep50.yaml)：batch=32、lr=0.001、SGD、cosine、1 epoch常数warmup、warmup lr=1e-5；训练增强是random_resized_crop、random_flip、normalize。
- [Dassl默认值](/data/zlh/code/CLIP/PromptFL/Dassl/dassl/config/defaults.py:153)和[优化器构造](/data/zlh/code/CLIP/PromptFL/Dassl/dassl/optim/optimizer.py:116)：weight_decay=5e-4、momentum=0.9、dampening=0、nesterov=False。
- [学习率调度器](/data/zlh/code/CLIP/PromptFL/Dassl/dassl/optim/lr_scheduler.py)：ConstantWarmupScheduler加CosineAnnealingLR，WARMUP_RECOUNT=True，默认eta_min=0。PromptFL的forward_backward在每个本地epoch最后一个batch之后推进调度器。
- [聚合函数](/data/zlh/code/CLIP/PromptFL/utils.py:76)：`average_weights`对客户端等权平均，不按训练样本数加权。

此官方快照存在入口不一致：脚本的`PrompFL`拼写、`TRAINER.PROMPTFL`与训练器读取的`TRAINER.COOP`、脚本引用目录与实际CoOp配置目录不一致。这里以实际PromptLearner、ViT配置、Dassl默认值及论文明确给出的参数为依据，没有直接执行其整套入口。

## 模型与可训练范围

BiomedCLIP文本编码器是PubMedBERT，输入使用其原生Tokenizer、位置编码、attention mask和pooler。固定的类别词embedding与连续ctx拼接后，通过`inputs_embeds`进入文本编码器：

```text
[CLS] [ctx_1 ... ctx_16] [class name] [.] [SEP] [PAD ...]
```

文字中的“Text Encoder前”指在文本输入embedding处加入可训练向量；文本编码器的权重不更新，但必须保留这条前向路径的自动求导，才能计算ctx梯度。图像编码器在no_grad下运行。

| 项目 | 当前PromptFL配置 |
|---|---|
| 可训练张量 | 仅`ctx`，shape=(16,768) |
| Context | 所有类别共享一套通用Context，CSC=False，类别词在end位置 |
| 初始化 | 默认随机Normal(mean=0,std=0.02)，ctx_init为空 |
| 冻结范围 | Vision、Text、嵌入、LayerNorm、pooler、投影、logit scale全部冻结 |
| 模型模式 | 冻结骨干保持eval；避免BiomedCLIP文本BERT dropout在Prompt训练时开启 |
| 分类 | 图文特征L2归一化，使用预训练logit scale；交叉熵训练 |
| 优化器 | SGD，名义lr=0.001、momentum=0.9、wd=5e-4、dampening=0、nesterov=False |
| Warmup | 每个客户端第一次本地epoch使用lr=1e-5 |
| 后续学习率 | 每完成一个本地epoch推进一次cosine，跨通信轮连续，不随其他客户端的训练推进 |
| 训练增强 | RandomResizedCrop(224, scale=(0.08,1), BICUBIC)、水平翻转0.5、CLIP归一化 |
| 统一预算 | batch=32、每轮1本地epoch、最多200轮、默认seed=0 |
| 精度 | 非量化，CUDA BF16 autocast；冻结模型和ctx保留FP32参数 |
| 参数量 | 12,288，即`0.012288M (0.006273%)`；分母为完整双塔BiomedCLIP 195,902,721 |

`--ctx_init`仍支持由初始词embedding初始化；在PubMedBERT上按实际子词token数量确定ctx长度，而非照抄OpenAI CLIP的词数。此时实际参数量以ctx形状为准。默认四个入口使用随机16-token Context。

## 余弦调度的预算适配

官方文件名虽为`vit_b16_ep50.yaml`，内容实际设置`MAX_EPOCH=5`。参考脚本使用每轮5个本地epoch、20个全局轮次及few-shot数据；本项目按已确定协议使用每轮1 epoch、最多200轮和现有数据划分。

本实现令`T = iters × wk_iters`，默认T=200。第e个本地epoch使用的学习率为：

```text
e = 1:  lr = 1e-5
e >= 2: lr = 0.001 × [1 + cos(pi × (e-2) / T)] / 2
```

这保留Dassl的warmup后重新计cosine时钟的语义。warmup不计入cosine时钟；因此不要声称第200轮使用的lr恰好是0。早停不改变预设T。该序列已与官方调度器在T=5和T=200时逐epoch对照。

每个客户端维护独立的SGD momentum及调度状态，并跨轮保存。官方原型串行复用一个local_trainer，且local_weights列表在轮外创建、state_dict未显式clone，不能把由此导致的跨客户端状态串用或张量引用问题当作算法要求。本项目按各客户端独立训练、只聚合当轮Prompt的联邦语义实现，不能宣称与官方原型入口逐位复现。

## 聚合与不同客户端类别

每轮只收集可见客户端的ctx，令m为可见客户端数：`ctx_global = (1/m) Σ ctx_i`。随后只把ctx广播给可见客户端。冻结骨干、类别token缓存和优化器状态不聚合；留出客户端不参与上传、平均或广播。这里的等权规则与本项目FedAvg+LoRA/FedSA-LoRA的样本加权规则不同，跨方法表格应如实说明。

COVIDXR不同客户端的类别顺序/数量不相同。客户端创建时按自己的类别列表构造后缀；服务器G/U评估前临时换成对应客户端类别，评估后恢复原类别，即使评估报错也恢复。类别切换不替换或重置ctx，不使用固定zero-shot文本特征代替学到的Prompt。

聚合广播后没有私有参数，在同一客户端的测试集和类别空间上G与P应相同。BACC、可见客户端宏平均、U和O，以及仅用验证X选模的规则沿用benchmark。

## 保存、通信及使用

四个CLIP脚本的`promptfl`分支均开启详细记录，并明确传入n_ctx=16、lr=1e-3、wd=5e-4、warmup_lr=1e-5；每10轮保存最新checkpoint，结束/早停时补存，每5轮验证并在X严格新高时保存最佳。

完整checkpoint包括ctx、各客户端SGD momentum、各自scheduler、随机状态及统计。配方指纹加入调度周期、warmup、冻结模式、类别空间和聚合规则，旧无调度/旧类别行为checkpoint不能用于新配置续训。配置文件按实际模板记录`[learned context] {name}.`，scheduler的step_unit为local epoch。

通信只包含ctx：FP32时每个可见客户端每轮上传49,152字节、下载49,152字节，共96 KiB。额外的冻结模型初始化分发和评估消息仍按统一通信口径处理。

```bash
CLIP_DATA_ROOT=/data/zlh/datasets/ \
CLIP_SAVE_DIR=/data/zlh/code/Fed-Beach/CLIP_new/ISIC_PromptFL/ \
bash tools/clip/run_isic_legacy_benchmark.sh 0 promptfl all
```

此处学习率等参数来自官方固定配方，不代表已在四个医学CLIP数据集上搜索到最优。

## 核验

- 95项CPU回归检查通过，覆盖Prompt独占梯度、冻结骨干确定性、客户端类别顺序/数量变化、异常后恢复、等权ctx聚合、留出模型NaN排除、通信计数、按epoch调度和精确断点续训。
- 直接读取官方PromptLearner源码，在BiomedCLIP的Tokenizer和embedding上比较generic/end配置：输入Prompt张量、输出logits、ctx梯度一致。该检查验证模板逻辑，不是声称BiomedCLIP与原OpenAI CLIP输出相同。
- 缓存的真实BiomedCLIP完成两次CPU FP32更新；只有ctx可训练，12,288个ctx元素均得到有限非零梯度，骨干无梯度；切换2类至3类后ctx逐元素保持不变。尚未执行新的GPU BF16完整实验。
