# CLIP FedSA-LoRA：实现核对、官方参数与全局模型改造

> 当前ISIC双骨干统一配方见[统一全参/LoRA框架](CLIP_UNIFIED_LORA.md)。本文件保留原方法与历史入口的配方依据。

2026-09-23核对。原实现已经覆盖双塔所有层Attention Q/K/V，并在训练通信时只聚合A；本次补齐文本LoRA dropout、Q/K/V独立dropout，按官方代码改为样本加权聚合A，统一四个入口的官方分类参数。按benchmark要求，服务器评估B改为可见客户端的算术平均，保留所有客户端自己的B。

## 依据与适配范围

- [FedSA论文](/data/zlh/thesis/CLIP/FedSA.pdf)，§4.1：A/B均可训练，基础权重冻结，只共享、聚合、广播A，B为客户端私有参数。§5.1和附录A.4 Table 6：LoRA系列用SGD，r=8、alpha=16；不同GLUE任务的最佳学习率不同，FedSA-LoRA的MNLI-m为0.02，QNLI为0.005。
- [官方仓库](https://github.com/Pengxin-Guo/FedSA-LoRA)，本地版本`5e616a06e806a8804e09820ddebfcbd2363f0a2f`，核对时工作树无修改。[官方GLUE配置](/data/zlh/code/CLIP/FedSA-LoRA/federatedscope/glue/yamls/fedsa-lora.yaml)给出r=8、alpha=16、dropout=0.05、lr=0.02，私有参数为`lora_B`和分类头。
- [训练默认配置](/data/zlh/code/CLIP/FedSA-LoRA/federatedscope/core/configs/cfg_training.py:38)和[优化器构造](/data/zlh/code/CLIP/FedSA-LoRA/federatedscope/core/auxiliaries/optimizer_builder.py:18)：SGD，未指定momentum/weight_decay，因此沿用PyTorch的0/0；无scheduler、warmup和梯度裁剪。官方每次本地训练重新创建SGD；无动量时保留同一SGD对象不改变更新规则。
- [官方聚合器](/data/zlh/code/CLIP/FedSA-LoRA/federatedscope/core/aggregators/clients_avg_aggregator.py:58)按客户端返回的样本数加权；[默认ignore_weight=False](/data/zlh/code/CLIP/FedSA-LoRA/federatedscope/core/configs/cfg_fl_setting.py:38)。本项目每轮完整遍历一次训练集，所以使用可见客户端训练集大小作为权重。
- [官方适配器构造](/data/zlh/code/CLIP/FedSA-LoRA/federatedscope/glue/model/adapter_builder.py:37)调用PEFT，依赖在[setup.py](/data/zlh/code/CLIP/FedSA-LoRA/setup.py:57)固定为0.12.0。[该版PEFT实现](https://github.com/huggingface/peft/blob/v0.12.0/src/peft/tuners/lora/layer.py)默认采用`alpha/r`、A的Kaiming uniform初始化、B初始化为0。论文§4.1对A写的是Gaussian；这里按用户要求以官方实际代码默认值为准。

官方没有CLIP配置：原分类实验使用RoBERTa-large、Attention Q/V、额外可训练分类头。这里遵照benchmark要求改为BiomedCLIP双塔全部层Q/K/V，通过图文余弦相似度分类，不增加分类头。不能称为原论文CLIP实验的完整复现，也不能将迁移的lr=0.02称为已验证的医学CLIP最优学习率。

## 当前四个数据集入口的共同配置

| 项目 | 当前FedSA-LoRA设置 |
|---|---|
| 模型 | BiomedCLIP，图像ViT 12层 + 文本PubMedBERT 12层 |
| LoRA位置 | 两塔所有层Attention Q/K/V，共72个投影、144个A/B张量 |
| 可训练范围 | 仅LoRA A/B；基础权重、bias、norm、MLP、输出投影及logit scale冻结 |
| r / alpha / 缩放 | 8 / 16 / alpha÷r=2；不是FedSA-rsLoRA |
| LoRA dropout | 两塔均0.05；Q、K、V各自采样，评估时关闭 |
| 初始化 | A Kaiming uniform，B为0；所有客户端复制同一个初始模型 |
| 优化器 | SGD，lr=0.02，momentum=0，weight_decay=0，nesterov=False |
| 学习率调度 / 梯度裁剪 | 无 / 无 |
| 分类目标 | 分类交叉熵；两侧特征L2归一化，保留预训练BiomedCLIP的固定logit scale |
| 图像预处理、文本模板 | 沿用各数据集现有CLIP预处理；`This is a dermoscopic image of {class_name}.`，文本特征动态计算 |
| 精度 | 非量化，CUDA BF16 autocast，模型和LoRA参数保持FP32 |
| 统一训练预算 | batch=32，每轮本地1 epoch，最多200轮，seed默认0 |
| 评估选模 | BACC；每5轮验证，X=(G_val+P_val)/2严格最大保存最佳权重；早停独立min_delta=0.001、patience=8、最低50轮 |
| 保存与记录 | 最新checkpoint每10轮及结束/早停轮保存；每轮loss、配置、源码快照、样本清单、每次评估G/P/U/O及图像记录 |
| 可训练参数 | 884,736：图像塔442,368、文本塔442,368；`0.885M (0.452%)`，分母195,902,721为完整双塔BiomedCLIP |

官方GLUE预算是batch=128、每轮10个mini-batch更新、1000轮、seed=123、FP16，官方评估为Accuracy；这些被本项目的统一预算、BF16、BACC和验证选模协议覆盖。原始“10 local update steps”不是10 epochs。此次仅FedSA配置使用上述SGD，FedAvg+LoRA仍保留自身官方CLIP-LoRA的AdamW、rank和缩放设置。

## A聚合、B平均与G/P/U

可见客户端集合为V，`n_i`为其训练样本数，`m=|V|`。

```text
每轮：客户端分别训练 A_i 和 B_i
      A_global = Σ(i∈V) [n_i / Σ(j∈V)n_j] · A_i
      只把 A_global 广播给可见客户端；B_i 原地保留

每次评估：B_global = (1/m) · Σ(i∈V) B_i
          G/U 使用 W0 + (alpha/r) · B_global · A_global
          P_i 使用 W0 + (alpha/r) · B_i · A_global
```

B平均只是服务器构造G/U模型的改造，不进入下一轮客户端训练。G验证和该次G/U测试复用同一个服务器B快照；P在聚合、广播A之后评估，仍用各自B。被留出客户端的A/B完全排除在聚合、B收集和通信计数外；不会通过`0*NaN`污染服务器。

这种G/U构造应在论文中单独声明。它用的是平均后的B与共享A，不是在聚合前平均各客户端`B_i @ A_i`，也不是对客户端预测做集成。U及任何测试指标均不参与选轮。

## 通信与恢复

训练每轮上传A、下载A；每个完整评估事件额外上传各可见客户端B一次，不广播B。统计到实际停止轮，并在最佳checkpoint内保留当时的效率快照。这里B确实因评估离开客户端，不能再声称B从不上传。

当前A、B各442,368个FP32参数，因此每个可见客户端训练每轮上传/下载各1,769,472字节，合计3.375 MiB；每次评估额外上传B为1.6875 MiB。这是张量字节估算；BF16 autocast不意味着传输张量自动为BF16。初始化分发、指标标量和协议封装等仍按[BENCHMARK_PROTOCOL](../BENCHMARK_PROTOCOL.md)口径处理。

checkpoint保存服务器和所有客户端状态，包括私有B、优化器、随机数状态、聚合样本数、B快照状态及通信计数。新的FedSA配方进入配置指纹，旧的等权A、加权B或缺少文本dropout的checkpoint不会混入新实验续训。应为新配置选择独立输出目录，避免和旧CSV结果混合。

四个现有CLIP启动入口的方法名均为`fedsalora`，没有新增单方法启动脚本。例如：

```bash
CLIP_DATA_ROOT=/data/zlh/datasets/ \
CLIP_SAVE_DIR=/data/zlh/code/Fed-Beach/CLIP_new/ISIC_FedSA/ \
bash tools/clip/run_isic_legacy_benchmark.sh 0 fedsalora all
```

## 本次验证

- 43项CPU回归检查通过，覆盖FedSA及原有FedAvg+LoRA、通信/协议和四个CLIP入口。FedSA检查覆盖不等样本数A聚合、算术平均B、私有B不覆盖、留出客户端排除、额外B上传、SGD同时更新A/B、恢复后下一轮所有客户端张量与连续训练完全相同。
- 缓存的真实BiomedCLIP完成两步CPU FP32前向/反向检查：图像12层、文本12层，全部144个A/B张量在第二步都有非零且有限的梯度，基础参数没有梯度；可训练参数884,736。该检查不等于GPU BF16完整训练或已得到正式实验性能。

本次完成实现校正和小规模验证，未启动新的FedSA正式实验。
