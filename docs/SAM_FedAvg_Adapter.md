# FedAvg–AdapterSAM†

> Nuclei七域、SAM/MedSAM双骨干的当前配置见 [统一Adapter框架](SAM_UNIFIED_ADAPTER.md)。本文件保留源实现与历史Fundus配方；当前unified本地优化已统一为跨轮保留状态的Adam。


入口 `fedavgadapter_sam`，结果目录 `result/SAM/fedavgadapter_sam/`。
采用零提示、非量化 SAM ViT-B、FP32；原始 SAM 全部冻结，只训练编码器/解码器 Adapter 和现有 OD/OC 输出头。

## 参考与适配范围

- `archive/reference/SAM/thesis/Adapter/FedAvg–AdapterSAM†.pdf` 实际为
  *FedFMS: Exploring Federated Foundation Models for Medical Image Segmentation*，MICCAI 2024。
- 本地源码：`archive/reference/SAM/code/Adapter/FedFMS`，commit
  `ad32ae2ca34bb478969737bc7fe27984307212bd`。
- 编码器位置与模块配方来自 `models/sam/modeling/image_encoder.py`、`common.py`。
- 解码器三个位置依据 [Medical SAM Adapter §3.2、Fig. 1(d)](https://arxiv.org/html/2304.12620v7#S3.SS2)。
  按用户要求，采用编码器每块 2 个、解码器每块 3 个 Adapter，区别于 FedFMS 的完整解码器微调。
  原论文 HyP-Adpt 需要外部提示；此处在同一位置使用普通残差 Adapter，保留零提示协议，因此标记 †。

这些是有来源的默认配方，尚未通过当前任务的验证集超参数搜索证明最优。

## 插入布局

瓶颈增量 `A(x)=D_fc2(GELU(D_fc1(x)))`，两层都有 bias。编码器每块：

```text
a = attention(norm1(x))                 # 沿用 SAM 的窗口与相对位置编码
y = x + a + A_attention(a)
z = y + MLP(norm2(y)) + 0.5 * A_mlp(norm2(y))
```

解码器每个 TwoWayAttentionBlock：

1. 原 self-attention 与 norm1 保持原样，包含第一块 skip_first_layer_pe 的特殊分支。
2. Token→Image 交叉注意力残差合并后，加 `A_token`，再进入 norm2。
3. `A_mlp` 与 token MLP 接收相同输入，乘 0.5 后加到原有残差，再进入 norm3。
4. Image→Token 交叉注意力残差合并后，加 `A_image`，再进入 norm4。

12 个编码器块 × 2，加 2 个解码器块 × 3，共 30 个 Adapter。
块外最终 token→image 注意力、所有原始 LayerNorm、prompt encoder、IoU 预测头均冻结。
原始输出 token 和 `no_mask_embed` 保留；points、boxes、masks 始终为 None，不从标签生成提示。

保留本项目原 SAM 的 norm1→窗口 padding 顺序；FedFMS 参考文件采用先 padding 后 norm1。
本适配保证 Adapter 增量置零时，带 padding 的窗口块与原 SAM 数值一致。
二维任务不创建参考源码中只供三维分支使用的 Depth_Adapter。

## 源代码优化配方

| 项目 | 默认值 | 依据 |
|---|---|---|
| 瓶颈宽度 | `int(d * 0.25)`：编码器 192，解码器 64 | FedFMS common.Adapter |
| 激活 | GELU | 发布代码；论文图中文字为 ReLU，此处明确跟随代码 |
| MLP 并行分支缩放 | 0.5，固定 | FedFMS 编码器 Block |
| 初始化 | nn.Linear 默认权重和 bias；上投影不额外置零 | common.Adapter |
| 优化器 | Adam，betas=(0.9,0.999)，eps=1e-8 | train_fed_sam.py |
| 学习率 / weight decay | 1e-4 / 0 | run_fed_sam_fundus.sh 与 Adam 默认参数 |
| 训练损失 | BCEWithLogitsLoss，正类权重 2 | train_fed_sam.py 的 criterion_G |
| 调度 / warmup / 梯度裁剪 | 无 | 参考训练循环 |
| 优化器状态 | 各客户端独立，跨轮保留 Adam 状态 | 在通信轮循环外创建 optimizer_clients |
| 聚合 | Adapter 与输出头按可见训练图像数加权平均、广播 | FedFMS / FedAvg |
| 精度 | FP32，非量化，不使用 AMP，关闭 TF32 | 本 benchmark 的统一要求 |
| 最大通信轮数 / 本地 epoch / batch | 200 / 1 / 4 | 本 benchmark 的统一预算 |

按所给 FedFMS 源码使用带正类权重的 BCE，不额外加入其他 SAM 方法的 Dice 训练损失。
Adam 状态跨轮保留是本方法的源代码配方；其余已有方法保持各自的优化器生命周期。
只在当前客户端训练时将其 Adam 状态加载到 GPU，其余客户端状态存于 CPU，且随断点保存。
优化器状态不属于私有预测模型参数，不参与通信；广播后 P=G。

## 数据、能力指标与早停

客户端依次为 REFUGE、ORIGA、G1020、Drishti-GS1，每折三个训练域、一个完全留出域。
当前划分统一使用`fundus_image_stratified_70_10_20_v1`，与其他SAM方法相同，详见[SAM数据划分说明](SAM_FUNDUS_SPLIT.md)。

- G：全局模型在可见客户端 test 上的 Dice，客户端等权平均。
- P：广播后的客户端模型在本地 test 上的 Dice；本方法无私有模型参数，P=G。
- U：全局模型在留出客户端全部图像上的 Dice；不参与训练、选模或早停。
- O=(G+P+U)/3。Dice 先逐图、逐 OD/OC 类计算，再在客户端内平均。
- 每 5 轮及最后一轮评估，仅用可见 validation 的 `X=(G_val+P_val)/2` 选模。
- X 任何严格新高都保存最佳权重和该轮各自的测试 G/P/U/O，不分别挑各项测试最大值。
- 沿用已有早停：patience=8 次评估，至少训练 50 轮；`min_delta=0.001` 仅控制
  早停计数重置，不限制最佳 checkpoint 保存。相对早停基准累计提升超过 0.001 时清零。
- 每 10 轮及停止轮保存 `_last.pth`，包含客户端 Adam、随机状态、最佳状态和早停计数。

## 效率与产物

默认可训练参数 **7,299,466**（其中输出头 10），占原版完整 SAM **7.79%**，显示 `7.3M(7.79%)`。
源码默认 1/4 宽度没有改成 LoRA 的参数预算；修改 `--adapter_mlp_ratio` 属于显式结构消融。
三个可见客户端每轮 FP32 参数上下行合计 `7,299,466 * 4 * 2 * 3 = 175,187,184 bytes`，
约 **167.07 MiB**，不含初始冻结骨干分发。分别报告到最佳轮、实际停止轮的累计通信。
Memory 为客户端训练阶段 PyTorch 峰值 allocated 的最大值，实际运行时测量。

每折保存 `_rounds.jsonl`、`_evals.jsonl`、最佳 `.pth`、最新 `_last.pth`、最终 `_result.json` 与
`_result.txt`。运行中评估和最佳标记写入 `_evals.jsonl`，最终结果取 X 最大轮的测试值。
`result/SAM/results.md` 汇总已完成折的 mean±std，并列出训练中的折。

## 运行与验证

在已分配的空闲 GPU 上运行四折：

```bash
SAM_PYTHON=/public/xingyuezhao/miniconda3/envs/fedfms/bin/python \
bash run_sam_benchmark.sh 0,1,2,3 fedavgadapter_sam all
```

忙碌 GPU 使用已有统一调度器 `/tmp/sam_queue/queue_sam_multi.sh`；本方法四折允许 GPU
均为 `0,1,2,3`，调度记录为 `result/SAM/logs/queue_all.log`。

`tests/test_sam_adapter.py` 覆盖源代码初始化/前向/梯度一致性、零增量路径等价、
解码器三个插入位置、零提示、冻结范围、真实 ViT-B 参数量、样本加权聚合及客户端 Adam
连续性、50 轮最低预算与 8 次评估早停、严格最佳测试快照，以及中断后状态恢复。
真实权重 GPU 验证已通过：GPU3、batch4、每个数据划分前8张真实眼底图像、2轮，FP32且关闭TF32，训练峰值29.88 GiB，每轮通信167.07 MiB；三个可见客户端的Adam步数均从2延续到4，G=P，所有能力指标有限。此为流程冒烟，不作为正式四折性能结果。记录见 `result/SAM/fedavgadapter_sam/logs/smoke_validation.json` 与 `smoke_validation.log`。

CPU 回归：`tests/test_sam_*.py` 与 `tests/test_launcher_protocol.py` 共90项、33个子测试通过。
跨模型 `tests/test_benchmark_protocol.py` 在 SAM 环境中因缺少 CLIP 依赖 `open_clip` 未能收集；
SAM 自身的选模、早停、续训及启动协议均已通过上述测试。

四折已于2026-10-16加入统一队列，GPU限制为0/1/2/3，提交记录为
`result/SAM/fedavgadapter_sam/queue_submission.json`。
