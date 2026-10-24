# FedAvg + PEGO-CLIP：双塔 Q/K/V、4 × rank-4 groups

> 当前ISIC双骨干统一配方见[统一全参/LoRA框架](CLIP_UNIFIED_LORA.md)。本文件保留原方法与历史入口的配方依据。

2026-09-23实现。用户描述中的“FEGO”按所提供论文、仓库及图片的PEGO实现，算法入口名为`fedpego`，模型名为`biomedclip_pego`。

## 官方依据

- [PEGO论文](/data/zlh/thesis/CLIP/PEGO.pdf)：ECCV 2024，*Parameter-Efficient Group with Orthogonal Regularization for Domain Generalization*。§3.3定义Preserve、Diversify及group求和；§4.2规定Adam、lr=5e-4、r=4、正则系数1e-3、每个源域batch=32。
- [官方仓库](https://github.com/JudgingH/PEGO)，本地版本`fb8700b4b92b0db168e1fb56b54d1631026c4f11`，核对时工作树干净。[run.sh](/data/zlh/code/CLIP/PEGO/run.sh)在VLCS/OfficeHome/TerraIncognita/DomainNet使用N=4、r=4、lr=5e-4、ld=1e-3；PACS为N=2。本实现按用户要求统一N=4。
- [算法与正则实现](/data/zlh/code/CLIP/PEGO/domainbed/algorithms/algorithms.py:114)、[LoRA group前向及初始化](/data/zlh/code/CLIP/PEGO/domainbed/networks/lora.py:174)、[默认超参](/data/zlh/code/CLIP/PEGO/domainbed/hparams_registry.py:20)、[优化器构造](/data/zlh/code/CLIP/PEGO/domainbed/optimizers.py:4)。实际为Adam，weight_decay=0，betas=(0.9,0.999)、eps=1e-8，无scheduler；group直接求和，不做alpha/r缩放，没有LoRA dropout。A初始化为Kaiming uniform，B为0。

官方只有图像编码器的Q/V LoRA及可训练线性分类头；这里按benchmark统一到BiomedCLIP图像+文本双塔全部层Q/K/V，用图文余弦相似度分类，冻结基础参数、投影头、logit scale，不增加线性分类头。文本特征动态计算，使文本LoRA获得梯度。

## 当前配置

| 项目 | 配置 |
|---|---|
| 注入位置 | 图像12层 + 文本12层的Q/K/V，共72个投影 |
| LoRA group | 每个投影4组，每组rank=4，组间独立初始化 |
| 前向 | `W + Σ(g=1..4) B_g A_g`；没有除以group数，无额外缩放 |
| 可训练量 | 1,769,472个参数，共576个A/B张量；`1.769M (0.903%)` |
| 百分比分母 | 完整双塔BiomedCLIP：195,902,721个参数 |
| 优化器 | Adam，lr=5e-4，wd=0，betas=(0.9,0.999)，eps=1e-8 |
| 正则系数 | `pego_lambda=1e-3`，乘在Preserve+Diversify的全模型总和上 |
| 训练预算 | batch=32，本地1 epoch，最多200轮，默认seed=0 |
| 精度 | 非量化，模型前向CUDA BF16 autocast，参数和正则计算为FP32 |
| 图像增强 | 官方RandomResizedCrop(224, scale=(0.7,1))、水平翻转、ColorJitter(0.3,0.3,0.3,0.3)、灰度概率0.1 |
| 归一化 | 沿用BiomedCLIP benchmark的CLIP均值/方差，训练与验证/测试一致；官方DomainBed使用ImageNet均值/方差 |
| 评估、选模 | BACC；每5轮验证；按X=(G_val+P_val)/2严格最大选模，独立早停min_delta=0.001、patience=8、最低50轮 |
| 权重保存 | 最新每10轮及结束/早停时保存；验证X创新高立即保存最佳 |

官方集中式训练通常为5000步，DomainNet为15000步，并将各源域batch拼接。这里是联邦客户端本地训练，再聚合；未照搬集中式步数及混合源域batch。官方FP16训练改为现有benchmark BF16协议。

`--lora_r`表示每组rank；`--pego_groups`表示每个投影的组数。PEGO不使用普通LoRA的alpha或dropout；为兼容通用参数记录，入口显式填`lora_alpha=r`、`lora_dropout=0`，非单位缩放或非零dropout配置会被拒绝。正则系数叫`pego_lambda`，与LoRA alpha区分。

## 正则项：遵照发布代码的转置方向

令`D_g=B_g A_g`。对两座编码器的每一层、每个Q/K/V投影分别计算：

```text
Preserve = Σ_g sum(abs(W D_g^T))
Diversify = Σ_(g<h) sum(abs(D_g D_h^T))
Loss = CrossEntropy + 0.001 × Σ_(tower, layer, Q/K/V)(Preserve + Diversify)
```

这里是矩阵所有元素绝对值的总和；不是平方Frobenius范数，也没有按层数、投影数、group数或参数数量归一化。Diversify只在同一投影的group间成对计算，每对计一次，不交叉混合Q/K/V或图像/文本层。

注意论文Eq.(4)/(7)写的是`W^T D_g`和`D_g^T D_h`，但官方执行代码写的是`W D_g^T`和`D_g D_h^T`，前者仅留作注释。两种目标通常不等价；本实现遵照用户“按官方代码”的要求采用后者，不能把代码结果说成两种公式完全等价。

增加K及文本塔后，正则覆盖的投影由24个变为72个；lambda保留1e-3，没有自动除以3。因此有效正则总量会变化，不代表已经在医学CLIP任务上调到最佳。调参只能使用可见验证集。

为减少正则开销，采用严格的矩阵结合律：`W D_g^T=(W A_g^T) B_g^T`，`D_g D_h^T=B_g(A_g A_h^T)B_h^T`。保留最后完整矩阵上的L1总和，未用低秩因子的范数近似。每个投影的正则图使用反向重计算，避免同时保留所有大矩阵中间结果；FP32实现与原FP16执行不要求逐位相同。

## 联邦聚合

服务器及所有客户端起始于同一个模型副本，因此group编号一致。令`p_i=n_i/Σ_visible n_j`为可见训练样本数权重。每轮本地训练后，对于每座塔、每层、每个Q/K/V和每个group g：

```text
A_global[layer, projection, g] = Σ_i p_i A_i[layer, projection, g]
B_global[layer, projection, g] = Σ_i p_i B_i[layer, projection, g]
```

两组因子分别下发到所有可见客户端。不会跨group平均，不对group重新排序或匹配，不在轮间重新初始化，不先聚合BA再分解，也不把group预测当作输出集成。客户端Adam动量独立保留并保存恢复；服务器不聚合动量。留出客户端不参与训练、加权、上传或广播。

所有A/B均共享，没有私有参数；聚合广播后的G/P在相同数据和标签空间下相同。U直接使用同一全局模型。O仍为(G+P+U)/3，测试O不参与选轮。

## 同参数量的普通LoRA配置

额外参数量对照可手动使用`--alg fedavglora --lora_r 16`：单组rank=16，保留FedAvg+CLIP-LoRA的AdamW、dropout=0.25、alpha=1、alpha/sqrt(r)缩放、余弦调度及官方增强。主表`fedavglora`仍为官方rank=2；rank=16不是独立方法入口，必须使用独立输出目录，避免覆盖同算法名的rank=2记录；rank进入配置指纹。

| 配置 | 每投影参数量 | 双塔Q/K/V总参数 |
|---|---|---|
| 普通LoRA，N=1、r=16 | 16 × (输入维度+输出维度) | 1,769,472 |
| PEGO，N=4、r=4 | 4 × 4 × (输入维度+输出维度) | 1,769,472 |

参数量相同不代表FLOPs或显存相同，PEGO额外计算Preserve/Diversify。此处是按各方法官方训练配方进行容量匹配比较；两者优化器、学习率、缩放和增强不同，不能将性能差异全部归因于正则项。若要做纯正则消融，应固定同一PEGO架构、优化器及其他超参，再比较`pego_lambda=0`与非零值。

## 启动与输出

仍只有四个CLIP启动脚本加一个VLM脚本。四个CLIP入口的`all`均包含`fedpego`，也可单独运行。示例：

```bash
CLIP_DATA_ROOT=/data/zlh/datasets/ \
CLIP_SAVE_DIR=/data/zlh/code/Fed-Beach/CLIP_new/ISIC_PEGO/ \
bash tools/clip/run_isic_legacy_benchmark.sh 0 fedpego all

# 可选的单折rank=16对照，不属于主表13方法队列
python main_leave_one_out.py --alg fedavglora --lora_r 16 \
  --dataset fed_isic2019 --root_dir /data/zlh/datasets/ \
  --save_path CLIP_new/ISIC_LoRA_r16 --unseen_client_id 0 \
  --record_details --checkpoint_every 10
```

PEGO默认开启详细记录：`*_config.json`记录全部参数/优化器/源码指纹，`*_source.zip`保存源码；checkpoint保存全部group、各客户端Adam状态、随机状态和统计。`*_training.csv`记录逐轮总目标；`*_training_components.csv`分开记录分类、Preserve、Diversify、加权正则及总损失，并生成对应曲线。验证和测试的loss为分类交叉熵，训练总目标不应与验证交叉熵解释为同一个量。`*_evaluations.jsonl`、`*_metrics.csv`、最终结果文件记录各阶段G/P/U/O、Best Round和Actual Rounds及效率指标。

通信覆盖所有group的A/B：FP32时每客户端每轮上传6.75 MiB、下载6.75 MiB，合计13.5 MiB，按实际停止轮累计。参数量含所有group，峰值显存的训练测量包括正则前反向，不把通信量相同误认为计算量相同。

## 验证

- CPU回归覆盖group求和、rank预算、Q/K/V及文本塔梯度、官方L1值和梯度、group独立聚合、通信统计、Adam状态与断点续训、损失分量图、四个启动入口及原有协议。
- 直接抽取并执行本地官方`_LoRA_qkv_timm`和`PEGO.update`的正则源码，在Q/V配置下验证前向、正则和各group梯度一致；Q/K/V扩展由独立测试覆盖。
- 缓存的真实BiomedCLIP完成两步CPU FP32前向/反向：72个投影、576个A/B张量都有有限非零梯度，基础权重没有梯度；训练参数1,769,472，约0.903%。这是实现验证，不代表GPU BF16完整实验或正式准确率。

本次没有启动新的正式训练。
