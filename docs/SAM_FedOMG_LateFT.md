# FedOMG＋Late FT–SAM†

> 历史实现：已退出当前SAM/MedSAM方法矩阵，不进入默认实验或当前结果表；内容保留用于旧实验溯源。当前方法见 [SAM方法表](SAM_METHODS.md)。

方法标识 `fedomg_sam`，结果目录 `result/SAM/fedomg_sam/`。根据请求中的 SAM 结构、
OD/OC 任务头和参考路径实现为 SAM 实验。训练范围与 FedAvg-LateFT、FedCAC-LateFT
相同，服务器采用 FedOMG 对客户端更新方向进行优化。

## 论文、代码与默认配方

论文为用户提供的 `archive/reference/SAM/thesis/Selective/FedOMG＋Late FT–SAM†.pdf`：
*Federated Domain Generalization with Data-Free On-Server Matching Gradient*，ICLR 2025，
arXiv:2501.14653v2。参考仓库 `archive/reference/SAM/code/Selective/FedOMG`，commit
`e1ddccabd1f4aab1443c117b472f4a5d65a74ad2`，上游 <https://github.com/skydvn/FedOMG>。

具体依据 `FedOMG-DG/algorithms/FedOMG/` 中的 `train_pacs_OMG.py`、
`utils/trainval_func.py`、`utils/fed_merge.py`。使用普通 PACS 域泛化路径，不额外组合 GA；
仓库 `system/` 的其他默认求解分支不是本次依据。

| 项目 | 本次配置 |
|---|---|
| 本地优化器 | SGD，lr=0.001、momentum=0.9、weight_decay=5e-4、dampening=0、nesterov=False |
| 优化器生命周期 | 每个客户端的动量跨轮保留；非活动客户端状态存 CPU，轮到该客户端时恢复 |
| 学习率日程 | 每本地 epoch 后 StepLR；step_size=int(200×0.8)=160，gamma=0.1；第161轮开始 lr=0.0001 |
| 本地损失 | 无权重、均值归约的独立像素 BCEWithLogitsLoss；由分类 CE 适配到可重叠的 OD/OC |
| 服务器 global_lr | 0.5，采用 PACS 发布代码默认值 |
| 搜索半径 c | 0.5 |
| 系数求解器 | logits 初始为0，softmax得到单纯形系数；SGD lr=25、momentum=0.5 |
| 求解次数 | 20次更新、21次目标函数评估，选择目标最小的迭代，而非直接取最后一步 |
| 训练预算 | 每客户端每轮1 epoch、batch4、最多200轮、seed0 |
| 精度与其他设置 | 非量化FP32，关闭AMP/TF32；无梯度裁剪，无warmup，无额外Dice或正类权重 |

**论文与源码存在差异：**论文表4写服务器 global lr=0.05，`train_pacs_OMG.py` 默认是0.5；
本次按用户“超参数优化器按照参考代码”的要求采用0.5，并将其写入命令、指纹和结果配置。
源码批量16、本地5 epochs、100轮改为统一的4/1/200预算；按最大预算的80%设置StepLR。
源码没有给出 Fundus/SAM 的最优参数，此处为可追溯的源码配方适配，未声称已经搜优。

## Selective 训练范围

复用 `network/SAM/sam_selective.py::configure_late_ft`：

- 训练图像编码器 `blocks[6:12]` 的所有原始参数，包括 Attention、MLP、块内归一化、bias 和相对位置参数。
- 训练参与分割损失的 Mask Decoder 及 `Conv2d(4,2,1)` OD/OC 输出头。
- 冻结前6块、Prompt Encoder、Patch Embedding、块外绝对位置嵌入、Neck、IoU prediction head。
- IoU token 参与 decoder 自注意力，仍可训练；不参与分割损失的 IoU 预测 MLP 冻结。
- 零提示：points/boxes/masks 都为 None，保留预训练 no_mask_embed；输入1024，输出256。
- 冻结 Neck 的参数，同时保留其前向的梯度通路，让梯度返回后6个编码器块。

共 **46,499,306** 个可训练参数，占原始 SAM 参数量 93,735,472 的 **49.61%**。
不新增 LoRA、Adapter 或学习提示参数。冻结参数不进入本地优化器、上传状态或 OMG 向量。

## 服务器更新及源码缩放

设本轮服务器可训练参数为 θ，各可见客户端训练后的参数为 θ_i，M=3。
样本权重 p_i=n_i/Σn_j，仅由可见训练样本数决定。源 `Cal_Weight_Dict` 使用数据字典中
`test` 的长度；本实验明确改为 train 长度，test/U 均不参与训练或权重设定。

保留源 wrapper 与 OMG 核心的组合，而非将其重新解释为普通加权平均：

1. 构造每个客户端行向量 `d_i = p_i * (θ_i - θ)`，只展开上述可训练集合 T。
2. `H = D @ D.T`；`s = mean(sqrt(diag(H)+1e-4))`；`H = H/s²`。
3. `h = mean(H,dim=1)`、`a = c*sqrt(mean(h)+1e-4)`。
4. 优化 logits 的 softmax 系数 q，最小化 `q.T@h + a*sqrt(q.T@H@q+1e-4)`，保留最佳 q。
5. `λ = a/(sqrt(q.T@H@q+1e-4)+1e-4)`；
   `g = Σ_i[(1/M + λ*q_i)*d_i] / (1+c²)`。
6. `θ_next = θ + global_lr*g`，广播到全部可见客户端。

因此 **c=0 时 g=Σp_i(θ_i−θ)/M**，不是标准 FedAvg 的完整加权更新；服务器 global_lr
还会再缩放一次。保留这个发布代码行为，不擅自补乘 M；日志写明实际更新系数。
冻结坐标的差分全为0，排除它们不改变上述数学目标。客户端数量根据本折可见集动态确定，
替代源 wrapper 的硬编码3；正式实验仍为3。源核心对M=50使用lr50，适配函数也保留该分支。

所有上传差分先 detach，在 CPU 上构建 Gram 矩阵和求解。仅M个logits构建服务器求导图，
不会反向传播到客户端 SAM。每轮重新初始化系数求解器；本地 SGD 动量则跨轮保留。
零更新可稳定返回零方向，非有限更新/目标直接报错。服务器不使用任何公共、验证或未见域数据。

## G/P/U、选模与续训

- G：广播后的同一个完整全局模型，在各可见 test 集上计算并宏平均。
- P：聚合、广播后的客户端模型；无私有模型参数，因此 **P=G**。私有 SGD 动量是训练状态。
- U：该全局模型在整个留出客户端上测试；不做目标域适应，不用于调参或选轮。
- O=(G+P+U)/3；X=(G_val+P_val)/2。本方法 X=G_val，但仍按统一接口报告。

每5轮及最后一轮评估，patience=8次评估、minimum=50轮。X的任意严格新高都保存最佳
checkpoint和同轮测试G/P/U/O，min_delta=.001只影响早停计数重置。每10轮及结束保存最新状态。
Checkpoint保存全局T、每客户端SGD动量及StepLR状态、完成轮数、训练范围、样本权重和超参数；
不保存中途只收集了部分客户端的轮。轮内中断回退最近完整checkpoint，恢复后保持学习率日程。

`*_rounds.jsonl` 同时记录本地loss、lr/next_lr以及服务器的样本权重、最佳单纯形系数、
最终有效差分系数、初始/最佳目标、归一化Gram矩阵、方向范数和服务器求解耗时。
评估只加载全局参数，不回写保存的参数或优化器状态。

## 通信、计算与验证

每客户端上传T的FP32参数、下载更新后的T：双向 `8*|T|` bytes。3个可见客户端每轮合计
**1,115,983,344 bytes（约1.0393 GiB）**，与FedAvg-LateFT同口径。服务器只处理既有上传
更新，不增加通信；求解确有CPU计算开销，单独记录耗时。通信为逻辑有效载荷计数，非实际网络抓包。
客户端GPU峰值由统一tracker在正式CUDA训练中测量；CPU求解不计作客户端显存。

`tests/test_sam_fedomg.py` 对照本地参考仓库的原始 `OMG` 和 `FedOMG` 函数，检查普通、
冲突、零更新及c=0的数值结果；独立持久化SGD/StepLR训练、实际小型SAM冻结范围、广播行为、
严格X选模、至少50轮早停和断点续训。真实ViT-B权重/1024输入/FP32/batch4功能验证报告
写到 `result/SAM/fedomg_sam/logs/real_cpu_validation.json`，与正式四折结果分开。

## 运行和结果

直接启动命令（现有共享队列已提交时不要重复启动）：

```bash
SAM_PYTHON=/public/xingyuezhao/miniconda3/envs/fedfms/bin/python \
  bash run_sam_benchmark.sh 4,5,6,7 fedomg_sam all
```

`SAM_PLAN_ONLY=1` 可只生成命令。共享队列以 `fedomg_sam:<fold>@4,5,6,7` 约束GPU范围；
四折只进入现有队列一次。来源哈希、实现快照、四折命令和提交记录分别保存在结果目录的
`implementation_manifest.json`、`implementation_source/`、`launch_plan.jsonl`、`queue_submission.json`。
正式各折完成后由 `tools/sam/summarize_sam.py` 汇总到 `result/SAM/results.md`。
