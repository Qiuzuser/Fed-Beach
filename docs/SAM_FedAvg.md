# SAM FedAvg 全参数微调核对

本方法是 `FedAvg + Full FT`（`--alg fedavg_sam`）。模型是原版 SAM ViT-B（`sam_vit_b_01ec64.pth`），
按 MedSAM 训练 **image encoder** 和 **mask decoder**，冻结 prompt encoder，另加一个两类输出头。
所有 SAM 方法统一零提示：不给任何点、框或掩码。数据为 Fundus 四个客户端，做4折留一域实验。

当前为 SAM 协议 v2（`sam_fundus_loo_v2`）。v1 每张图输入一个固定 (0,0) 正点：这个点落在眼底图左上角的黑色背景上，
没给框时 SAM 还会自动补一个 not-a-point 占位 token，且 IoU 预测头被计入可训练参数。v1 的结果已删除，v1 的
checkpoint 不能用于 v2 续训。

## 依据与适配边界

- [MedSAM 论文](https://www.nature.com/articles/s41467-024-44824-z)（Ma et al., Nat. Commun. 15, 654, 2024）：
  全参数微调 image encoder 与 mask decoder，prompt encoder 冻结。
- MedSAM 官方仓库核对版本 `d71e8a1a99ad751840a22a7fa3ecfb4166fb1488`，
  [train_one_gpu.py](https://github.com/bowang-lab/MedSAM/blob/d71e8a1a99ad751840a22a7fa3ecfb4166fb1488/train_one_gpu.py)：
  - 第219–220行冻结 prompt encoder；
  - 第274–278行 AdamW 只优化 image encoder + mask decoder，`lr=1e-4`、`weight_decay=0.01`；
  - 第284–286行损失为 `DiceLoss(sigmoid=True, squared_pred=True, reduction="mean")` + `BCEWithLogitsLoss()`。
- FedAvg：McMahan et al., AISTATS 2017，按客户端样本数 n_k/n 加权聚合。参考代码
  [shaoxiongji/federated-learning](https://github.com/shaoxiongji/federated-learning/tree/5a9da1acd210aef030ff3841665c6d0cc0c8be23)：
  `models/Fed.py` 对客户端权重等权平均，`models/Update.py` 每次本地训练新建优化器。
- `network/SAM/segment_anything/modeling/` 原样复制自上述 MedSAM 版本的 `segment_anything/modeling/`（Apache-2.0，
  许可证见同目录 `LICENSE`）。`build_sam.py` 只去掉了权重缺失时的交互式下载，改为直接报错。

适配边界：

- **提示**：MedSAM 训练和推理都用 GT 推出的框提示，训练时四边随机外扩 0–20 像素。
  这里训练、验证和测试都调用 `prompt_encoder(points=None, boxes=None, masks=None)`：
  - 稀疏提示序列为空，稠密提示是预训练的 `no_mask_embed`（不替换成全零），位置编码保持原样；
  - 整个 prompt encoder 冻结，包括 `no_mask_embed`、`not_a_point_embed` 和点类型嵌入；
  - 官方实现此时按 batch=1 返回，这里把两种提示显式扩展到实际 batch，不为凑 batch 加假点；
    MedSAM 版 mask decoder 在图像与提示 batch 相同时逐图对应，不会把图像重复 B 次。

  评估留出域时同样不使用任何由标签得到的提示。
- **IoU 预测头**：它的输出不参与损失，拿不到梯度，因此冻结，不计入可训练参数和通信量。
  IoU token 仍在解码器注意力中与 mask token 交互，照常训练。
- **输出**：MedSAM 取单个 mask 上采样到 1024×1024。这里取 mask decoder 中 4 个 mask token 的 256×256
  低分辨率掩码，经 1×1 卷积得到 OD/OC 两类 logits；损失和指标都在 256×256 上计算，与标签分辨率一致。
  输出头不属于原版 SAM，与 `综述/` 实验的两类输出头（FedOurs 的 `seg1`）相同。
- **输入**：像素除以 255 落在 [0,1]，不做 SAM 自带的均值/方差归一化，与 MedSAM 相同。
- **batch**：按本 benchmark 统一设为 4；MedSAM 单卡脚本默认 2。
- **聚合**：按 FedAvg 论文样本加权，不采用参考代码的等权平均。

## 实际配置

| 参数 | 值 |
|---|---|
| 模型 | 原版 SAM ViT-B，`sam_vit_b_01ec64.pth`，非量化 |
| 精度 | FP32：不用 AMP/BF16，并关闭 TF32（`torch.backends.cuda.matmul.allow_tf32 = False`、`torch.backends.cudnn.allow_tf32 = False`） |
| 提示 | 零提示：points、boxes、masks 均为 None，按 batch 扩展稀疏/稠密提示 |
| 训练部位 | image encoder + mask decoder + 两类输出头；prompt encoder 与 IoU 预测头冻结 |
| 可训练参数 | 93,596,650；原版完整 SAM 共 93,735,472，Params 记为 93.6M(99.85%)，分母不含输出头 |
| 优化器 | `torch.optim.AdamW`，lr=1e-4、wd=0.01、betas=(0.9,0.999)、eps=1e-8，无调度，无梯度裁剪 |
| 损失 | soft Dice（sigmoid、平方和分母、平滑项 1e-5）+ BCE，等权相加，与 MedSAM 数值一致 |
| 优化器生命周期 | 每个客户端每轮从全局模型开始，新建 AdamW，不跨轮保留状态 |
| 最大轮数 / 本地 epoch / batch | 200 / 1 / 4 |
| 聚合 | 全部可训练参数按可见客户端训练图像数 n_k/n 加权平均，服务器在 CPU 上以 FP32 累加 |
| P | 广播后客户端模型即全局模型，P=G，评估时直接复用 G 的结果 |
| 随机性 | seed 0；每轮各客户端的数据顺序由 (seed, 轮次, 客户端) 决定，续训后不变 |
| GPU 使用 | 每折一个进程、一张卡，可见客户端按编号串行训练 |

## 数据划分

客户端编号：0 REFUGE、1 ORIGA、2 G1020、3 Drishti-GS1。当前使用本项目固定的图像级70/10/20清单，详见[SAM数据划分说明](SAM_FUNDUS_SPLIT.md)。

- 可见客户端：固定清单的train/validation/test；按空/非空OC及面积比例分层，划分seed=0。
- 留出客户端：全部图像只用于U，不参与训练和选模。共享原始fold0文件不改写。

| 客户端 | train | validation | test | 留出时 U 的图像数 |
|---|---:|---:|---:|---:|
| REFUGE | 840 | 120 | 240 | 1200 |
| ORIGA | 455 | 65 | 130 | 650 |
| G1020 | 714 | 102 | 204 | 1020 |
| Drishti-GS1 | 71 | 10 | 20 | 101 |

图像为1024×1024×3，有效标签为256×256×2的完整OD与OC。公共加载器从源盘缘/OC掩码计算`OD=通道0 OR 通道1`，OC保持通道1，遵循`fundus_full_od_oc_v1`；详见[统一标签任务](SAM_FULL_OD_OC.md)。固定清单仍是图像级划分，缺少患者映射，不能保证同患者多图不跨集合。新结果默认写入`result/SAM/full_od_oc_70_10_20/<方法>/`，旧划分或盘缘任务断点不能续训。

## 指标与选模

- **Dice**：logit>0（即 sigmoid>0.5）二值化，逐图逐类计算；预测与标签都为空时记 1。
  G1020 有 229/1020 张图的 OC 标签为空，这个约定直接决定这些图上的 OC 分数。
  每个客户端先对图像平均，再对 OD/OC 两类平均。
- **G**：当前全局模型在各可见客户端测试集上的 Dice，再对客户端等权平均。
- **P**：聚合、广播后各客户端模型在自己测试集上的 Dice，对客户端等权平均；FedAvg 中 P=G。
- **U**：当前全局模型在留出客户端全部图像上的 Dice。**O**=(G+P+U)/3。
- **选模与早停**：每5轮及最后一轮评估，在可见客户端 validation 上算 X=(G_val+P_val)/2。
  - X 严格新高就保存最佳 checkpoint；
  - 只有 X > early_stop_ref + 0.001 才清零未改善计数；
  - 计数达到8且已训满50轮时停止。
- 单折报告验证 X 最大那一轮的测试 G/P/U/O，最终报告4折均值±标准差。

## 效率指标

| 列 | 口径 |
|---|---|
| Best Round | 达到最佳验证 X 的轮次；另列实际训练轮数 Actual Rounds |
| Params | 可训练参数量（占原版完整 SAM 的比例），如 93.6M(99.85%) |
| Comm. | 每轮每个可见客户端上传本地可训练参数、下载聚合结果，按 FP32 张量字节数累计；三个可见客户端每轮约 2.1 GiB。汇总表给出累计到最佳轮（达到该性能所需）和累计到停止轮（协议口径）两列。不含初始模型分发、评估时的模型分发和指标标量 |
| Memory | 客户端训练阶段 PyTorch 峰值已分配显存（`max_memory_allocated`），对各客户端取最大；不含评估峰值，不是 nvidia-smi 读数。batch 4 时约 33.8 GiB |

## 输出与续训

SAM 结果按方法分目录，`result/SAM/<方法>/` 下放该方法的全部结果，汇总表写在 `result/SAM/results.md`。
本方法的输出目录为 `result/SAM/fedavg_sam/`，文件前缀为 `fedavg_sam_unseen<k>_seed<s>`：

| 文件 | 内容 |
|---|---|
| `_result.json` / `_result.txt` | 最佳轮的验证与测试指标、各客户端明细、效率快照（最佳轮与停止轮）、配置 |
| `_evals.jsonl` | 每次评估的全部指标与效率快照 |
| `_rounds.jsonl` | 每轮各客户端的训练 loss 与耗时 |
| `.pth` | 最佳 checkpoint（验证 X 严格新高时保存） |
| `_last.pth` | 最新 checkpoint：每10轮及停止时覆盖保存，含选模/早停状态、效率累计量、随机数状态和当时的最佳模型状态 |
| `logs/` | 启动脚本写出的完整训练日志 |

两种 checkpoint 均被 `.gitignore` 的 `*.pth` 规则排除。`--resume`（启动脚本默认带上）从 `_last.pth` 续训，
处理分三步：

1. 先核对配置指纹，包括协议版本（含 SAM 协议 v2）、划分协议、超参数和留出客户端，不一致就拒绝续训。
2. 删掉 `_rounds.jsonl` / `_evals.jsonl` 中将要重跑的轮次。
3. 用保存的最佳模型状态重写 `.pth`。

默认设置下 GPU 训练不保证逐位复现（未开启 `torch.use_deterministic_algorithms`，cuDNN 等算子可能选用非确定性算法），重跑的轮次可能与中断前略有差异。所以最佳 checkpoint 以续训起点的选模状态为准。

## 验证

- `tests/test_sam_components.py`：
  - validation/test 对半划分与确定性、真实 fold0 各集合大小；
  - Dice 约定，损失与 monai `DiceLoss + BCEWithLogitsLoss` 数值一致；
  - 通信与显存统计；
  - FedAvg 按样本加权、每轮新建优化器、冻结参数不训练也不上传；
  - 真实 SAM 的可训练参数量 93,596,650、分母 93,735,472，prompt encoder 与 IoU 预测头冻结；
  - 零提示前向（缩小的图像编码器、原版解码器）：prompt encoder 只收到三个 None，稀疏提示为空、稠密提示等于
    `no_mask_embed`，整个 batch 一起前向与逐张前向的结果一致。
- `tests/test_sam_main.py`：
  - 用小模型替身在 CPU 上跑主循环，中断后续训与一次跑完的结果逐位一致；
  - 早停轮次、到最佳轮/到停止轮的通信量；
  - 已完成实验再续训不会重训，配置不同则拒绝续训；
  - 汇总表与启动脚本参数。
- `tests/test_launcher_protocol.py`：SAM 启动脚本的协议参数、GPU 分配和结束后的汇总调用。
- GPU 冒烟测试（v2，每个划分 8 张图、2 轮）：Params 93.6M(99.85%)，训练峰值显存 33.76 GiB，2 轮通信 4.18 GiB。
  真实 SAM 零提示前向时，4 张图整批与逐张计算的 logits 最大差 7.9e-5，属于浮点舍入，确认逐图对应。
  在 A800 上，FP32 每个训练 step（batch 4）约 1.03 s，开启 TF32 约 0.37 s，本实验按要求不开启。
  因此每轮约 6–10 分钟，取决于留出哪个客户端。

## 运行

```bash
SAM_PYTHON=/public/xingyuezhao/miniconda3/envs/fedfms/bin/python \
bash run_sam_benchmark.sh 1,2,3 fedavg_sam all      # 每张卡一个串行队列；重复同一命令即可续训
python tools/sam/summarize_sam.py --save_dir ./result/SAM --print   # 训练中也可随时查看进度
```

单折重跑：`bash run_sam_benchmark.sh 1 fedavg_sam 3`（留出 Drishti-GS1）。
