# FedSPU–SAM†：SAM / MedSAM 的选择性个性化联邦微调

> 当前双骨干统一范围、优化器与方法矩阵见 [Selective统一框架](SAM_UNIFIED_SELECTIVE.md)。

方法入口：`--alg fedspu_sam --recipe unified`；实现版本 `sam_fedspu_v1`。
支持 SAM ViT-B、MedSAM ViT-B，默认使用 Nuclei 七域、单通道细胞核头。
论文中的基础 FedSPU（Algorithm 1）是算法来源；SAM神经元映射、统一Adam及评估时序是本项目适配。

## 来源与适配边界

- 原论文：[FedSPU: Personalized Federated Learning for Resource-Constrained Devices with Stochastic Parameter Update](https://ojs.aaai.org/index.php/AAAI/article/view/34172)，AAAI 2025，Algorithm 1、Eq.(3–4)、Fig.3。
- 本地论文：[FedSPU–SAM†.pdf](../archive/reference/SAM/thesis/Selective/FedSPU–SAM†.pdf)。
- 作者仓库：[ZiruNiu0/FedSPU](https://github.com/ZiruNiu0/FedSPU)，本地版本 `a84aee82a31e9e0e6d6ee28367ef48e550f8801b`。
  核对了 `CIFAR10/spues.py`、`spues_client.py` 和 `util.py` 中的随机神经元选择、部分参数合并及贡献者加权聚合。
- SAM可训练范围参考 [Parameter Efficient Fine-Tuning of Segment Anything Model for Biomedical Imaging](https://openreview.net/pdf/517e60c9c8f6a2b714e1a7749c0276426c5f97b5.pdf)，并按用户规定统一为下面的候选池和解码器设置。

原代码使用CNN、SGD和可选客户端退出式早停。本适配保留完整网络、随机神经元连接选择、
局部历史和部分聚合机制；按用户统一框架使用持久Adam、全部可见客户端参与，以及P_val早停。
不启用论文Algorithm 2的客户端退出式ES。原CNN里的展平索引、BN规则和Python循环不直接套入SAM。

## 训练范围与选择映射

| 部分 | 设置 |
|---|---|
| 编码器候选C | 全部12个原始Blocks；Q/K/V/O、MLP、块内LayerNorm、bias和相对位置参数，85,147,136个标量 |
| 固定冻结 | Patch Embedding、绝对位置嵌入、Neck、Prompt Encoder与预训练no_mask_embed |
| 始终活动D | Mask Decoder参与分割的全部原始参数及5参数细胞核头；含IoU token，排除IoU预测头，共3,925,733个标量 |
| 计算图 | 完整前向与必要反向传播；不剪枝、不添加PEFT模块；冻结Neck仍传递到编码器的梯度 |
| 优化 | FP32 MaskedAdam，lr=1e-4、betas=(.9,.999)、eps=1e-8、wd=0；无warmup、调度或裁剪 |
| 分割损失 | 公共BCEWithLogitsLoss(pos_weight=2, reduction='mean')，没有额外本地正则 |

FedSPU原始权重的活动条件是两端神经元均活动。对SAM采用以下显式映射：

1. 在残差通道维选取一组索引，跨12层残差通路保持同一通道身份；相应LayerNorm和输出bias使用同一索引。
2. 每个Block独立选择注意力的head内坐标，同层各head及Q/K/V共享这组坐标；相对位置向量的对应坐标随之选择。
3. 每个Block独立选择MLP隐藏神经元；两个线性层使用相同隐藏索引。
4. 线性权重的掩码为输入、输出神经元索引的笛卡尔积；bias只按输出索引选择。
   相对位置参数选择相应head内坐标的全部空间偏移。D不使用选择掩码。

这些约束处理Transformer残差、注意力和共享相对位置向量的通道对应关系，是SAM适配约定，
并非声称原CNN源码给出了唯一的Transformer映射。每个客户端独立采样，按轮重采样，
随机数发生器与数据顺序分离；不使用训练标签、validation或留出域来选择索引或校准预算。

## 实际预算

自动枚举网络形状决定的比例断点，选择最接近编码器50%标量参数量的神经元比例。
这不是模型效果或验证集超参数搜索。

| 项目 | SAM-B / MedSAM-B |
|---|---:|
| 名义神经元比例p | 0.7080078125 |
| 残差通道 | 543 / 768 |
| 每个注意力head的活动坐标 | 45 / 64 |
| 每块MLP隐藏神经元 | 2,175 / 3,072 |
| 单轮活动编码器参数 | 42,568,956 |
| 编码器活动比例 | 49.9945835% |
| 与后6层参考预算的差值 | −4,612 |
| 加上D后的单轮可更新参数 | 46,494,689，约原版SAM的49.60% |
| 实际求梯度的候选参数 | 89,072,869 |

`Params`主字段报告单轮可更新坐标，同时在JSON的`gradient_candidate_params`和
`selective_activity`中报告完整梯度候选规模、状态字节数、各客户端平均/最大活动量及累计更新并集。
实现使用稠密前向和反向计算，不能把约50%活动参数解释为约50%的计算、显存或优化器存储。

## 联邦与P评估时序

设本轮活动掩码为M_i^t。本地训练前，客户端在这些坐标上接收服务器值，
其余编码器坐标保留本地历史；D始终使用当前共享值。
本地训练只更新M_i^t内的编码器坐标及全部D。

服务器对每个坐标，仅在上传了该坐标的客户端之间按训练图像数重新归一化加权。
如果无人上传某坐标，服务器保留上一轮值。D按全部源客户端训练图像数执行普通FedAvg。
作者Flower代码的`num_examples`取DataLoader批次数；这里按统一协议使用训练图像数。

为按用户要求在“聚合、广播后”评估P，下一轮的部分下载提前至本轮末：

1. 聚合得到新的全局模型。
2. 为各客户端生成M_i^(t+1)，只覆盖这些编码器坐标；其余坐标保留刚训练后的本地值。D全部广播。
3. 评估G/P/U；P采用步骤2之后的完整客户端模型。
4. 下一轮直接使用已经保存的M_i^(t+1)训练，不再次采样或替换编码器参数。

对于相同掩码序列，这与原方法在下一轮开头执行部分下载的本地训练起点相同。
P的评估时点按本综述协议调整，不能与原论文在局部训练后评估的数字混称为同一协议。
G/U使用完整服务器模型，不平均客户端P模型。任何评估调用均不重采样或改写客户端历史。

## 严格冻结与恢复

`MaskedAdam`逐参数坐标维护FP32一阶矩、二阶矩和int64更新次数。
仅活动坐标执行Adam递推和偏差校正；非活动坐标的参数、两个矩及次数逐位保持不变。
始终活动的解码器/头使用同一更新公式；各客户端状态独立，广播不清零、不聚合状态。

每个完整轮次的checkpoint保存：服务器参数、各客户端完整编码器历史、当前待训练掩码、
上一轮训练掩码、各客户端采样随机状态、Adam状态及参数名映射、轮数、累计选择并集和统计。
恢复验证模型范围、神经元映射、参与客户端及训练样本权重的一致性。
最佳和last保存、P_val选模、min_delta与patience沿用公共协议。

通信计入活动编码器和全部D的FP32值，以及对应神经元索引的int64字节，分别计算上下行。
每轮统计本轮上传及本轮末的下一轮部分广播；初始预训练模型分发按公共口径排除。
P直接使用部分广播后的客户端模型，不增加参数传输。G需要临时补齐未广播的服务器坐标：
每客户端每次额外下载`4×(候选编码器参数数−本次部分广播参数数)`字节，默认170,312,720字节。
这些值仅用于临时全局评估，不写入客户端私有历史；无需上传整套私有模型。
模拟器在CPU保存客户端历史不算网络传输；未照搬原Flower临时客户端实现中额外携带整套
personal model的进程管理载荷。报告的是本项目训练活动参数/索引及分布式G评估的逻辑通信协议，
版本`sam_distributed_evaluation_comm_v2`；旧“评估通信为0”的历史记录保留原口径，不与新版混合汇总。

六个客户端的稠密持久状态较大：两轮GPU验证中，单份完整方法状态约10.76 GiB；
last还包含最佳状态，文件可能更大。状态存储规模与单轮活动参数预算分别报告。

## 使用与验证

只检查双骨干七折计划（14个任务）：

```bash
SAM_PLAN_ONLY=1 bash run_sam_benchmark.sh 5 fedspu_sam all
SAM_PLAN_ONLY=1 bash run_medsam_benchmark.sh 7 fedspu_sam all
```

单骨干入口：

```bash
SAM_PLAN_ONLY=1 bash run_sam_benchmark.sh 5 fedspu_sam all
python main_sam.py --dataset nuclei --backbone medsam --alg fedspu_sam --validate_only --device cpu
```

只有移除`SAM_PLAN_ONLY=1`才会提交正式训练。本次仅完成实现与验证，不提交FedSPU正式七折队列。
默认结果目录为`result/SAM/nuclei_70_10_20/sam_unified_v1/{sam,medsam}/fedspu_sam/`。
`--spu_target_fraction`允许单独做不同预算的辅助实验，进入恢复指纹。

CPU测试：[test_sam_fedspu.py](../tests/test_sam_fedspu.py)。验证包括独立标量Adam数值对照、
暂停/重新激活、完整SAM参数预算、未选择连接不变、贡献者聚合、部分广播后P、通信字节与断点恢复。
双骨干GPU验证使用真实Nuclei图像、batch4、六个可见客户端、两轮训练，并检验完整方法状态序列化往返。
验证归档：[sam_fedspu_validation_20261023.json](audits/sam_fedspu_validation_20261023.json)。
