# CLIP 实际 batch、对比集合与梯度累积协议

核查日期：2026-10-22。本文件确定 batch 的实验口径并记录当前源码行为，没有更改任何方法的损失、训练入口或已有结果。

## 确定的主实验口径

CLIP 的 batch=32 指每个客户端的一次实际训练 batch，梯度累积步数为1。对使用 batch 内图文对比损失的方法，对比集合为该客户端当前 batch 的全部图文配对；不跨客户端共享特征，不使用额外 memory bank 或历史负样本队列。

| 名称 | 主协议 | 解释 |
|---|---|---|
| 实际前向 batch | 32；尾批按实际大小 | 一次本地前向处理的图像数 |
| 对比 batch | 当前实际 batch 的大小 b | 同一次对比损失共享归一化分母的图文配对数；仅适用于相应对比损失 |
| 梯度累积步数 | 1 | 不累积多个独立小 batch 的对比损失来冒充更大对比集合 |
| 每次参数更新的样本数 | 通常32，尾批为b | 指某个本地优化步骤，不把其他客户端样本计入 |
| 负例来源 | 同客户端、同一步的非配对位置 | 不包含别的客户端、历史 batch 或留出域 |
| 正例规则 | 保留原方法 | 当前 FedCLIP/FedMedCLIP 的正例为图文配对矩阵的对角线 |
| 文本重复处理 | 保留原方法的重复类别文本 | 不静默去重，也不静默改为多正例损失 |

32是本项目选择的共同微调预算，不是原始CLIP论文规定的通用最优batch。多个客户端各用32个样本，并不构成一个跨客户端的大对比batch。

## 为什么普通梯度累积不等价

以图像到文本方向为例，令 s 为相似度、tau 为温度：

```text
L_i = -log[exp(s_ii/tau) / sum_{j=1..b} exp(s_ij/tau)]
```

分母依赖整个对比集合。将32个样本拆成4个8样本batch并分别算损失，分母只覆盖各自的8个候选；平均4次梯度不会补回跨小batch的图文比较。对称的文本到图像方向同理。

| 实现 | 每次更新涉及样本数 | 每个锚点的候选数 | 非配对候选位置数 |
|---|---:|---:|---:|
| 一次前向32，完整对比损失 | 32 | 32 | 31 |
| 四次前向8，各算独立损失后普通梯度累积 | 32 | 8 | 7 |
| 分块提取/重算，但计算完整32样本的对比目标 | 32 | 32 | 31 |

最后一种需要正确的缓存、重算和梯度传播机制，不能仅凭配置中写了 accumulation_steps=4 就认为已经实现。

## 当前项目的具体方法

| 方法 | 当前损失和batch依赖 |
|---|---|
| FedCLIP、FedCLIP＋GA† | `class_logits[:, labels]` 从 B×C 类别logits构造 B×B 配对logits，执行双向交叉熵；每实际batch一次更新 |
| FedMedCLIP | 同样的 B×B 对比损失，另有分类CE、沿batch维归一化的CRKD，以及私有MLP中的BatchNorm；每实际batch一次更新 |
| FedAvg全参数、FedAvg+LoRA、FedSA-LoRA、FedAvg+PEGO、PromptFL、Selective Layer FT、FedSPU | 基础监督为B×C类别预测CE；C为任务类别数。各方法仍保留自己的正则、选择或额外训练步骤 |
| FedPGP | B×C分类CE，加C×2的提示文本表征对比项；该项不是B×B图像/文本样本对比 |
| TRIP | B×C分类CE加类别维教师目标；没有当前batch的B×B图文配对损失 |
| CLIP-AST | 分类CE、图像/文本一致性、类别logits KL；发布目标的名称`ce_scl`不能据名称误判成B×B样本对比 |

源码定位：

- [FedCLIP损失与循环](../alg/CLIP/fedclip.py)。
- [FedMedCLIP损失与循环](../alg/CLIP/fedmedclip.py)、[私有MLP](../network/CLIP/fedmedclip_mlp.py)。
- [分类CE训练循环](../util/clip/training.py)、[数据加载器](../datautil/clip/prepare_data.py)。
- [FedPGP](../alg/CLIP/fedpgp.py)、[TRIP](../alg/CLIP/tripclip.py)、[CLIP-AST目标](../network/CLIP/clip_ast.py)。

当前已检查的CLIP训练路径未使用跨batch梯度累积、跨客户端特征all-gather或GradCache。这里的确认只涉及batch语义，不表示FP32精度迁移已经完成，精度差异见[精度协议](NUMERICAL_PRECISION_PROTOCOL.md)。

分类CE并不因名称相同就与图文对比CE等价。对固定模型、固定类别候选、无batch耦合算子的可分解CE，按正确样本权重累积可以重现大batch梯度；BatchNorm、batch统计、随机性、更新时机及方法特有目标仍需另行核查。

## 重复类别文本与尾批

当前FedCLIP/FedMedCLIP将图像标签转换为类别描述文本，同一类别可以在一个batch内出现多次。因此31个非对角候选位置不能描述成31个不同负类别，甚至不能全部视为语义负例。

若锚点类别在当前batch出现n_c次，则b-1个非对角位置中，n_c-1个属于同类重复文本，其余b-n_c个是其他类别的样本位置。当前代码保留对角线正例的原方法约定。同类多正例处理或去重会改变损失，若要研究应另设消融，不作为batch修正暗中加入。

DataLoader不强制丢弃尾批。FedCLIP/FedMedCLIP对2至31个样本的尾批使用实际b构造b×b损失；b=1时按现有实现跳过更新，FedMedCLIP的BatchNorm也是保留此例外的原因。其余支持单样本的方法可以照常使用该样本。不要声称全部方法在每一步都拥有恰好31个非配对位置。

FedMedCLIP已记录`trained_samples`和`skipped_singleton_samples`；FedCLIP循环虽然跳过singleton，但目前没有同等的返回统计字段。建议记录每轮实际batch大小分布、跳过样本数、类别重复率及优化步数；本文件没有声称现有结果已包含全部这些统计。

## 显存不足时的处理

主实验优先保持真实32样本batch，使用不改变损失集合的激活重算等措施。

FedCLIP/FedMedCLIP的骨干冻结，若冻结编码器处于固定eval模式、输出不依赖其他batch样本，可在同一个32样本逻辑batch内分块提取无梯度特征，拼接后将32份特征一起送入可训练模块，计算完整32×32损失。FedMedCLIP的可训练BatchNorm与CRKD仍必须看到完整32样本。该方案是可行的实现路线，不是当前代码已启用的功能。

对需要更新编码器的图文对比方法，可采用GradCache/OpenCLIP式特征缓存与重算，保留完整逻辑batch的分母和跨microbatch比较。重算必须保持同一次参数状态以及必要的随机状态；不能仅detach缓存特征而丢掉可训练编码器梯度。若存在BatchNorm等batch耦合层，还需保持这些层的batch语义。采用前应与真正batch32比较损失及参数梯度，并单独记录额外前向计算成本。

如果调整为真实batch8并使用普通累积，应标明“前向batch8、对比batch8、更新batch32”，不能纳入原batch32对比设置而不披露变化。

## 论文与官方实现依据

1. [Radford et al., Learning Transferable Visual Models From Natural Language Supervision, ICML 2021，§2.3、Figure 3](https://proceedings.mlr.press/v139/radford21a/radford21a.pdf)：CLIP由当前batch的N个配对构造N×N相似度矩阵，并采用双向交叉熵。
2. [Pham et al., Combined Scaling for Zero-shot Transfer Learning，§4.1–4.2](https://arxiv.org/html/2111.10050v3)：图文对比学习研究明确解释普通GradAccum不能直接用于完整对比目标，并给出保留全部相似度关系的重算方案。
3. [Gao et al., Scaling Deep Contrastive Learning Batch Size under Memory Limited Setup, RepL4NLP 2021，§1、§3.3](https://aclanthology.org/2021.repl4nlp-1.31.pdf)：明确说明分块独立损失的负例更少，提出Gradient Cache；其主要实验是文本检索，是机制依据，不能说成原生CLIP微调实验。
4. [OpenCLIP官方README：Gradient accumulation](https://github.com/mlfoundations/open_clip#gradient-accumulation)：`accum-freq`方案缓存多个microbatch的特征并额外重算前向，不是只累积各小batch独立对比损失。
5. [Cheng et al., Breaking the Memory Barrier of Contrastive Loss via Tile-Based Strategy, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Cheng_Breaking_the_Memory_Barrier_of_Contrastive_Loss_via_Tile-Based_Strategy_CVPR_2025_paper.html)：在CLIP上通过分块计算完整对比目标降低内存占用，支持“分块计算”与“缩小负例集合”需要区分。

## 本地数值核验

使用当前`fedclip_contrastive_loss`函数，取固定随机种子的32×8合成类别logits，标签为8类重复4次。一次完整损失与4个大小为8的小batch独立损失的平均得到：

| 项目 | 结果 |
|---|---:|
| FedCLIP完整batch32损失 | 3.978829 |
| FedCLIP四个batch8损失的平均 | 2.565007 |
| 两种方式对logits梯度的最大绝对差 | 0.0137862 |
| 普通分类CE相同对照的梯度最大绝对差 | 0 |

该CPU探针使用固定参数且没有BatchNorm/dropout，用于核对损失与梯度的区别，不是模型训练结果。损失数值变化本身不足以证明梯度不同，所以同时检查了梯度。

## 可写入论文的表述

> CLIP各方法的标称本地训练batch为32，梯度累积步数为1。对于采用batch内图文对比目标的方法，对比集合限定为当前客户端同一batch的全部配对，并保留各方法原有的正例与重复文本处理规则；不跨客户端共享负例，也不使用历史队列。最后不足32个样本的batch按实际大小处理，方法不支持的单样本batch予以跳过并披露。实际前向batch、对比batch与每次参数更新的样本数分别报告。
