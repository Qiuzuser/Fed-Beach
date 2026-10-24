# FedDG-GA–AdapterSAM†

> Nuclei七域、SAM/MedSAM双骨干的当前配置见 [统一Adapter框架](SAM_UNIFIED_ADAPTER.md)。本文件保留源实现与历史Fundus配方；当前unified本地优化已统一为跨轮保留状态的Adam。


`feddgga_sam` 将 FedDG-GA 的 Generalization Adjustment 接入零提示 Adapter-SAM：按可见客户端模型在聚合前、后的 validation Dice 差值，动态调整下一轮聚合权重。使用官方仓库的 **FedAvg+GA** 版本。GA 本身是聚合机制，不需要额外的私有模型、公共图像或教师网络。† 表示 SAM/分割任务适配，不声称复现原论文的分类数值，也不声称源码参数已经是 Fundus 上搜索得到的最优参数。

## 参考资料

- Ruipeng Zhang et al., **Federated Domain Generalization with Generalization Adjustment**, CVPR 2023；用户提供的 [PDF](../archive/reference/SAM/thesis/Adapter/FedDG-GA–AdapterSAM†.pdf)，Algorithm 1、Eq. (3)。
- [MediaBrain-SJTU/FedDG-GA 本地源码](../archive/reference/SAM/code/Adapter/FedDG-GA)，commit **8d03a24a2af2155dc0b8978afacfdb659146bf62**。用户给出的 `FedDG-GAa` 路径实际不存在，对应已下载仓库为 `FedDG-GA`。
- `algorithms/fedavg/train_pacs_GA.py`：执行顺序、默认 lr/GA step、等权初始化及权重衰减。
- `utils/weight_adjust.py`：实际的差值归一化、符号、clip 和权重归一化。
- `utils/trainval_func.py`：SGD、跨轮动量、每 epoch StepLR。
- Med-SA / FedFMS 的 Adapter 位置沿用 [FedAvg–AdapterSAM† 说明](SAM_FedAvg_Adapter.md)，共用 `network/SAM/sam_adapter.py`。

## SAM 结构与精度

SAM ViT-B 全部原始参数冻结，非量化 FP32；不开 AMP/BF16/TF32。训练、validation、test 和未见客户端评估都不输入点、框或掩码，prompt encoder 调用 `points=None, boxes=None, masks=None`，保留预训练 `no_mask_embed`。

图像编码器 12 块，每块两个 Adapter：注意力输出先经过带内部残差的 Adapter，再进行 block 残差相加；另一个无内部残差的 Adapter 与 MLP 并行，乘 0.5 后相加。掩码解码器两个双向注意力块，每块三个 Adapter：token→image 残差之后、与 token MLP 并行、image→token 残差之后。最终块外注意力不新增 Adapter。

共 30 个 Linear→GELU→Linear Adapter，瓶颈 d/4，编码器 192、解码器 64；含 bias、默认 Linear 初始化、无 dropout。零提示条件下用普通残差 Adapter 替代提示条件 HyP-Adpt。加上项目共有的 4→2 卷积输出头，共 **7,299,466 可训练参数，7.79%**。不解冻 LayerNorm 或 IoU 预测头。

## 优化与聚合

| 项目 | 正式配置 |
|---|---|
| 本地优化器 | SGD，lr=0.001，momentum=0.9，wd=5e-4，dampening=0，nesterov=False |
| 动量 | 按源码每客户端独立，跨轮保留；非活动状态移到 CPU，随 checkpoint 恢复 |
| 调度 | StepLR，每个本地 epoch 后 step；step_size=floor(0.8×200)=160，gamma=0.1 |
| 本地训练量 | 每客户端每通信轮 1 epoch；200 轮上限，训练 batch=4 |
| 本地损失 | 无正类加权的 BCEWithLogitsLoss，按 B/C/H/W 取均值 |
| 初始聚合权重 | 每个可见客户端 1/3，与样本量无关 |
| 默认 GA step | 源码入口的 0.2 |
| GA 反馈 | 每轮、每客户端，聚合前后的同一 validation split 上的平均 Dice |
| 聚合范围 | 全部 Adapter 与输出头；冻结 SAM 不传输、不优化 |

原分类 CE 改为逐像素独立 BCE，因为 OD/OC 可重叠；不加额外 Dice loss、正类权重、proximal 或 Fourier/RSC 正则。没有移植分类任务的 224 像素随机裁剪、颜色增强和 ImageNet 归一化，沿用本项目 Fundus 1024×1024 输入、256×256 标签及 [0,1] RGB 约定。

源码默认 5 local epochs × 40 rounds；本项目统一为 1 epoch × 最多 200 rounds，并使用用户要求的 batch4。保留按总 epoch 的 80% 衰减：第 1–160 轮训练 lr=1e-3，第 161–200 轮为 1e-4；早停可能先于衰减。所有参数值来自上述配方或现有 SAM Adapter 结构，没有声称完成新任务的超参数搜索。

每轮执行顺序：

1. 客户端从本轮全局参数开始，使用自己的持久 SGD 动量训练一个 epoch。
2. 当本地训练结束时，先在该客户端 validation 上取得 `b_i`（before Dice）。
3. 用此前已有权重 `w_i` 聚合本轮所有本地 Adapter/输出头并广播，得到本轮全局模型。
4. 用该全局模型在相同 validation split 上取得 `a_i`（after Dice）。
5. 根据差值更新权重，供**下一轮**聚合使用；本轮不会用新权重再聚合一次。

设 `gap_i = a_i - b_i`，源码 accuracy 的高优方向在 Dice 上保持相同。客户端的 Dice 因聚合下降时 gap 为负，增加其权重。三客户端的更新为：

```text
r = round_idx（从 0 开始）
d_r = ga_step_size - (r - 1) * ga_step_size / iters
q_i = clip(w_i - gap_i / max_j(abs(gap_j)) * d_r / 3, 0, 1)
w_next_i = q_i / sum_j(q_j)
```

保留源码的 `(r-1)` 索引偏移；正式 200 轮时传入的 d_r 从 0.201 开始，最后一次为 0.002。若推广至其他可见客户端数量，代码的 1/3 写为 1/M；本实验 M 始终为 3。所有 gap=0 时保持权重不变，防止原实现 `0/0`。clip 后总量为零的极端自定义配置也回退旧分布；默认 step 不会触发此情况。非有限反馈直接报错，避免写入无效模型。

## 论文与发布源码的区别

本实现按用户给定**发布源码**复现，并明确保留以下选择：

| 方面 | 论文 | 发布源码及本实现 |
|---|---|---|
| GA 信号 | Eq. (3) 使用减去均值 μ 的 gap | 使用原始 after−before，除以最大绝对值，不做均值中心化 |
| 默认步长 | 正文报告 d=0.05 | FedAvg+GA 入口默认 0.2，函数内部再乘 1/3 |
| 步长衰减 | `(1-r/R)×d` | `d-(r-1)×d/R`，保留这个偏移 |
| 权重使用时间 | Algorithm 1 以前一轮本地模型相对当前全局模型的 gap 先调整，再聚合新模型 | 当前轮先聚合、评估，再调整下轮权重；第一轮等权 |
| 循环轮数 | R 轮 | 原入口 `range(comm+1)` 多执行一轮；本实现服从统一协议，严格最多200轮 |
| 最佳模型 | 分类评价 | 原入口按加权 validation accuracy；本实现按统一宏平均 Dice 的 X 选模 |

因此不能把本实现描述为逐字实现论文的中心化 Eq. (3)。它是公开 demo 的 FedAvg+GA、零提示 Adapter-SAM 版本。

## G / P / U / O 与验证边界

- **G**：广播后的全局模型，在可见客户端 test 上取客户端宏平均 Dice。
- **P**：广播后的各客户端模型；没有私有模型参数或可变 BN buffer，故 **P=G**。客户端保留的 SGD 动量只是训练状态，不影响当前推理。
- **U**：同一全局模型在留出客户端全部图像上的 Dice，无测试时微调。
- **O**：`(G+P+U)/3`。

GA 每轮使用可见客户端 validation 标量调整权重，这是方法规定的反馈，不使用 test 或未见客户端信息。GA 内部反馈与外部选模评估是两个频率：**选模每5轮**（以及最终轮），`X=(G_val+P_val)/2`，patience=8次评估，minimum=50轮，最多200轮。GA 每轮反馈不会增加早停计数。与统一协议一致，min_delta=.001 只用于重置早停计数；**X 的任何严格新高均保存最佳 checkpoint 和同一轮测试 G/P/U/O**。

保存与恢复包括全局 Adapter/输出头、下一轮权重、各客户端 SGD 动量与 StepLR 状态，以及主循环的选模、随机状态和效率计数。中断后从完整通信轮边界恢复，重跑未保存轮次。正式任务只留下一个客户端作为 U，四折分别留出 REFUGE、ORIGA、G1020、Drishti-GS1。

## 开销及产物

Params 为 7,299,466（7.3M，7.79%），不存在第二套私有模型参数。每轮三个客户端的 FP32 参数上传+下载 **175,187,184 B = 167.07 MiB**。GA 使用已经上传的参数和正常广播，不增加模型张量通信；初始化骨干和小量反馈标量沿统一口径不计入参数通信。客户端峰值显存按训练阶段统计，GA 的额外 validation 不混入训练峰值。

`*_rounds.jsonl` 的 `aggregation_feedback` 记录本轮使用权重、聚合前后 Dice、gap、实际 GA step、下一轮权重、6次 validation 调用和耗时；总轮耗时包括这些反馈评估。`components` 记录每客户端 BCE、步数、实际/下一轮 lr。每次早停评估还存客户端级 OD/OC Dice 和能力指标。

```bash
# GPU 空闲时直接运行；本次请求由已有统一调度器在 GPU 0/1/2/3 上排队。
SAM_PYTHON=/public/xingyuezhao/miniconda3/envs/fedfms/bin/python \
  bash run_sam_benchmark.sh 0,1,2,3 feddgga_sam all
python tools/sam/summarize_sam.py --save_dir result/SAM
```

结果写入 `result/SAM/feddgga_sam/`，前缀 `feddgga_sam_unseen{0..3}_seed0`；`.pth` 为最佳模型，`_last.pth` 为续训断点，`_result.json/.txt` 为最佳 X 对应的测试结果，日志在 `logs/`。小规模验证产物与正式四折隔离。

测试 `tests/test_sam_feddgga.py` 直接对照本地官方权重更新函数，并检查零 gap、clip、等权初始化、下一轮生效、独立 SGD/StepLR 数值参照、验证数据边界、断点恢复及最佳轮次/50轮下限。Adapter 插入位置、冻结与零提示的结构检查沿用 `tests/test_sam_adapter.py`。

完整 SAM 回归与启动协议检查：**106 passed，33 subtests passed**。四折正式任务已加入现有统一调度器，仅允许 GPU 0/1/2/3；提交配置及进程核验见 `result/SAM/feddgga_sam/queue_submission.json`。

2026-10-16 在 GPU 3 上完成真实 SAM ViT-B checkpoint / Fundus 的两轮功能验证：每个划分前8张、batch4、每轮评估并存断点。两轮记录的 GA 更新与官方 `weight_adjust.py` 对照通过，第二轮使用第一轮的下一轮权重；122个 Adapter/输出头张量及各客户端动量均为有限 FP32，StepLR/权重均随断点保存，G=P，最佳 X 与同轮 G/P/U/O 核对通过。客户端训练峰值 **29.851 GiB**。验证时 `iters=2`，相应压缩了调度长度；正式任务仍为最多200轮、完整数据和5/8/50协议。检查报告与日志见 `result/SAM/feddgga_sam/logs/smoke_validation.json/.log`，不计入正式四折成绩。
