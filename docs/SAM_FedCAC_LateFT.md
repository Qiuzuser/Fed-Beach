# FedCAC＋Late FT–SAM†

> 历史实现：已退出当前SAM/MedSAM方法矩阵，不进入默认实验或当前结果表；内容保留用于旧实验溯源。当前方法见 [SAM方法表](SAM_METHODS.md)。

方法标识`fedcac_sam`，结果目录`result/SAM/fedcac_sam/`。按请求中的SAM结构、OD/OC任务头
及参考路径实现为SAM实验。图像编码器后6个原始blocks与有效Mask Decoder/任务头训练，
其余冻结；复用`network/SAM/sam_selective.py`，参数范围与FedAvg＋Late FT相同。

## 原论文、代码及训练配方

- 用户提供的`archive/reference/SAM/thesis/Selective/FedCAC＋Late FT–SAM†.pdf`为
  *Bold but Cautious: Unlocking the Potential of Personalized Federated Learning through
  Cautiously Aggressive Collaboration*，ICCV2023，arXiv:2309.11103v1。
- `archive/reference/SAM/code/Selective/Fling`，commit
  `faebd06575adc9531d79fea60321777bad6d5f65`。
- 主要依据：`fling/component/client/fedcac_client.py`、
  `fling/component/group/fedcac_group.py`、`fling/component/client/base_client.py`、
  `fling/utils/compress_utils/fed_avg.py`、`flzoo/cifar10/cifar10_fedcac_resnet_config.py`
  和`flzoo/default_config.py`。

| 项目 | 当前配置与来源 |
|---|---|
| 优化器 | SGD lr=0.1、momentum=0.9、weight_decay=0、dampening=0、nesterov=False；官方CIFAR-10示例及PyTorch默认 |
| 生命周期 | 每客户端每轮重建，动量不跨轮保留；按BaseClient.train |
| 调度／裁剪 | 无，默认scheduler为fix，源码train_step没有裁剪 |
| 关键参数比例τ | 0.5；论文建议起点与CIFAR-10公开配置 |
| 协作参数β | 100；CIFAR-10公开配置，按实际通信轮r计算r/β，不随200轮上限拉伸 |
| 训练损失 | 官方无权重分类CE适配为OD/OC独立二元BCEWithLogitsLoss，均值归约，不新增Dice/正类权重 |
| 训练预算 | 每可见客户端每轮1 epoch，batch4，最多200轮，seed0 |
| 精度 | 非量化FP32，无AMP/BF16，TF32关闭 |

源示例为5个local epochs、batch100、300轮、seed2，按benchmark改为上述预算。
CIFAR-100示例使用τ=.4、β=170，不是本次默认配置。源码没有医学SAM的最优超参数，
此处采用可追溯的CIFAR-10配置，不声称已经在Fundus上搜优。FedAvg-LateFT的FedFMS
Adam/加权BCE配方与本方法不同，因此结果差异不能单独归因于聚合机制。

## 训练范围与参数选择

- 训练编码器`blocks[6:12]`全部原始参数：Attention、MLP、块内LayerNorm、bias、相对位置参数。
- 训练Mask Decoder参与分割损失的参数及OD/OC输出头。
- 冻结前6块、Prompt Encoder、Patch Embedding、块外位置嵌入、Neck、IoU prediction head。
- 所有阶段points/boxes/masks均为None，保留预训练no_mask_embed；输入1024，输出256。
- 共46,499,306个可训练参数，占原始SAM 93,735,472的49.61%；不新增LoRA/Adapter/Prompt。

关键掩码只针对上述可训练集合T，冻结参数不进入敏感性或重合度统计。冻结Neck仍允许
梯度通过其前向计算返回后6块。关键/非关键两部分都参与本地优化，τ不是可训练参数比例。

对每个参数张量，保留源码的选择规则：

1. `importance = abs((w_after - w_before) * w_after)`；w_before是本轮训练开始时的个性化状态。
2. 选`int(τ * numel)`个最高重要性值，以最小入选值为阈值，包含全部并列项。
3. 阈值≤1e-10时，如存在>1e-20的重要性，改用其中最小值作阈值。
4. 当入选数量为0时掩码全False；当数量>0但整个可训练张量的重要性全0时，保留源码
   全部标为关键的行为。实际关键比例可能超过τ，日志记录实际比例。

采用bool掩码以降低存储，语义与原int掩码一致。非有限参数/重要性直接报错，避免污染后续状态。

## 聚合、广播与G/P/U

每轮流程与Fling的FedCAC聚合路径一致：

1. 客户端从上一轮已经组合好的个性化模型开始训练，计算当前掩码并上传所有T参数。
2. 服务器对全部T坐标按可见训练样本量加权平均，得到完整全局模型w_g，包括关键坐标。
3. 按有向掩码重合度选择协作客户端：
   `overlap(i,j)=1-|m_i-m_j|_1/(2*|m_i|_1)`；不改为Jaccard，不对负值截断或强制对称。
4. 排除自比较，按源码FP32计算
   `threshold=mean_overlap+(r/β)*(max_overlap-mean_overlap)`，首轮r=1。
5. 每个客户端的协作集合包含自身与达到阈值的其他可见客户端，等权平均它们的本地更新后
   参数，得到u_i。
6. 广播后客户端模型为`m_i*u_i+(1-m_i)*w_g`，同时作为本轮P评估模型及下一轮本地训练起点。

关键参数会在选定协作者之间共享，不是始终不上传或只保留自己的值。协作者平均等权，
完整全局平均按样本量，二者不能混淆。原论文Eq.(9)写等权全局平均，公开Fling实现使用
sample_num权重；本次明确采用发布代码。均衡源任务两者等价，当前不等样本量时不等价。

空关键掩码时原公式分母为0，适配定义该行非自身重合度为0，其关键分支为空，P直接取
完整全局参数；单客户端退化情形仅与自身协作。保留源码对阈值并列的处理，因此若所有
重合度相同，即使r>β也可能继续协作，未擅自加“β轮后强制全部私有”的规则。

- **G/U**：同一完整服务器模型，分别测试可见test和整个留出域；不另行平均或选择私有头。
- **P**：聚合、广播后已经组合的客户端模型，各自测试本域；不是聚合前的本地模型。
- **O**=(G+P+U)/3；**X**=(G_val+P_val)/2；不保证P=G，也不保证P一定高于G。
- 仅可见训练数据决定掩码和协作者，validation只用于X选模；test/U不参与协作选择。

官方通用pipeline末尾有额外local finetune；本实验按用户规定的广播后P和统一预算评价，
不执行这一步。评估加载G/P只改变工作模型，不回写已保存的全局或个性化状态。

## 早停、日志与续训

每5轮及最后轮评估，patience8次评估、至少50轮。X任意严格新高保存最佳checkpoint及
同轮测试G/P/U/O，min_delta=.001仅控制patience重置。每10轮与结束时保存最新状态。

Checkpoint含完整T全局参数、各客户端广播后T参数、bool关键掩码、已完成轮数及协作信息。
不保存跨轮SGD动量，因为源码每轮重建。范围、客户端、τ、β校验防止错误续训；中断在
轮内时回到最近完整轮。K/τ/β/momentum/lr等进入主循环配置指纹。

`*_rounds.jsonl`为每客户端记录BCE、步数、lr、关键数量/比例、协作者、重合度和阈值；
完整掩码留在checkpoint，不展开写入JSON。

## 通信与计算口径

沿论文Algorithm 1的完整传输形式计费：每客户端上传T的FP32参数及bool掩码，下载完整
全局T参数和协作T参数。Mask为每元素1字节，没有声称实现1-bit打包。

- 每客户端上行：`(4+1)*46,499,306=232,496,530 B`。
- 每客户端下载：`8*46,499,306=371,994,448 B`。
- 三客户端每轮合计：`1,813,472,934 B`，约1.689 GiB。

这是单进程模拟的张量协议估算，并非实测网络流量。未额外计算初始化骨干、评价模型分发、
指标或传输协议头。发布Fling的trans_cost没有完整核算这些字节，因此不直接使用其报告数。
非活动参数与掩码存CPU，客户端仅持有一个完整SAM工作模型；参数数量按一个模型的实际
可训练集合计，不把多客户端副本相加。CPU掩码计算耗时计入轮耗时，GPU训练峰值据实记录。

## 运行与验证产物

```bash
SAM_PYTHON=/public/xingyuezhao/miniconda3/envs/fedfms/bin/python \
  bash run_sam_benchmark.sh 0,1,2,3 fedcac_sam all
```

正式四折加入统一调度器，允许GPU仅0/1/2/3，保留现有队列先后顺序。实际提交状态见
`result/SAM/fedcac_sam/queue_submission.json`，命令见`launch_plan.jsonl`，
代码快照及来源哈希见`implementation_manifest.json`。

`tests/test_sam_fedcac.py`直接抽取本地Fling原函数，对照关键掩码、协作者平均和广播后的
参数；另验证SGD重建、完整全局/个性化状态隔离、真实SAM冻结范围与零提示、通信、
严格X保存和50轮下限，以及中断后的个性化状态/掩码/轮次恢复。

全部GPU已有任务时，真实checkpoint、1024输入、FP32/batch4功能验证使用CPU，两个可见
训练客户端各一个batch，执行完整聚合、广播、恢复、G/P推理。它不构成正式四折精度或
GPU显存结论，结果与日志保存到`logs/real_cpu_validation.json/.log`。
