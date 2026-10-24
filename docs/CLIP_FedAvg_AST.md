# FedAvg + CLIP-AST†（双塔）

当前双骨干ISIC实验已改为[统一Selective框架](CLIP_UNIFIED_SELECTIVE.md)：`main_clip.py --alg clipast`，
只选择视觉12个Block中的原始参数，冻结文本；FP32、预训练温度、逐轮重建AdamW、G_val每轮选模。
以下双塔、固定100尺度、BF16与持久优化器说明仅对应旧入口，不适用于当前统一实验。

本方法将 CVPR 2025 的集中式 CLIP-AST 适配到联邦训练。† 表示本项目的联邦适配，不能将其描述为原论文已经验证的联邦域泛化算法。原文的 ImageNet → ImageNetV2 / Sketch 结果不直接证明其在未见医院上的效果。

## 依据

- 论文：`/data/zlh/thesis/CLIP/FedAvg + CLIP-AST.pdf`，第3节、公式11，表3。
- [论文在线版](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhang_Adaptive_Parameter_Selection_for_Tuning_Vision-Language_Models_CVPR_2025_paper.pdf)。
- [官方代码](https://github.com/uyzhang/CLIP-AST)，本地 `/data/zlh/code/CLIP/CLIP-AST`，提交 `7c73f39`。
- `main.py`：`compute_adaptive_lrs`、`search`、`train`、两次调用 `main` 的入口。
- 发布配置 `configs/caltech101.yaml`；代码只附带这一份数据集配置，不能称为已经在本项目医疗数据集上调优过。
- 相关实现的 MIT 声明保留在 [CLIP-AST license](licenses/CLIP-AST.txt)。

## 可训练位置

使用统一的非量化 BiomedCLIP，保留双塔选择。图像侧12个 Transformer Blocks、PubMedBERT 文本侧12层，每层有16个候选参数张量：Q/K/V 的 weight/bias、Attention 输出投影的 weight/bias、两个块内 LayerNorm 的 weight/bias、FFN 两个线性层的 weight/bias。

视觉侧 packed QKV 拆成六个独立原参数张量，数值初始化来自原权重切片，参数总数和初始化函数不变；不引入 LoRA、Prompt 或 Adapter。文本侧按相应的 BERT 子层映射。分数相同采用官方 OpenAI CLIP 块参数顺序稳定排序。

Patch/词嵌入、位置嵌入、块外归一化、最终视觉/文本投影和 logit_scale 保持冻结。分类始终使用固定模板 `This is a dermoscopic image of {class_name}.`，但文本特征每个训练 batch 重新编码并保留梯度。输出 logits 固定乘100，和官方代码一致。COVIDXR 各客户端使用自己的类别词表；更换全局评估词表不修改模型参数。

这明确是此前“Selective 仅视觉 Blocks”约束的双塔例外，按本次用户要求保留原算法。不能再将这组比较写成所有 Selective 方法训练位置完全相同。

## 官方方法参数与联邦协议

| 项目 | 当前默认值 | 来源或适配 |
|---|---|---|
| 优化器 | AdamW | 官方两阶段一致 |
| 初始学习率 | 2e-5 | 发布 YAML |
| betas | (0.9, 0.999) | 官方 AdamW 未覆盖的 PyTorch 默认值 |
| epsilon | 1e-4 | 官方显式配置；亦用于选择分数 |
| weight decay | 0.01 | 官方 AdamW 未覆盖的默认值；所有有梯度参数同等应用 |
| 每层选择数 K | 6 / 16 | 发布 YAML，两塔分别逐层选择 |
| 选择阶段 | 每个可见客户端额外1 epoch | 官方 search_epoch=1；联邦分布式实现 |
| 图像 / 文本 / logits 一致性系数 | 1 / 1 / 1 | 发布 YAML；不误用函数的10/25备用值 |
| 文本系数 | 默认跟随图像系数 | 官方 main 覆盖 kd_txt_loss；显式单独覆盖视为消融 |
| 梯度累积 / 梯度裁剪 | 1 / 无 | 当前默认训练路径 |
| 学习率日程 | 每次优化更新后 cosine，eta_min=0 | 官方 CosineAnnealingLR |
| batch / 最大轮次 / 本地 epoch | 32 / 200 / 1 | benchmark；原 Caltech 配置为 batch64、集中式30 epoch |
| 模型 / 计算精度 | BiomedCLIP / BF16 autocast | benchmark；参数和优化器状态为FP32，一致性损失在FP32计算 |
| 性能指标 | BACC | benchmark；原文采用 Accuracy |

发布代码两阶段均使用：

`CE + λ_image * L1(image, frozen_image) + λ_text * L1(text, frozen_text) + λ_logits * KL`

image/text 都先进行 L2 归一化。KL 的方向为教师到学生：`F.kl_div(log_softmax(student), log_softmax(teacher), log_target=True, reduction='sum') / logits.numel()`，即除以 **B×C**，不是仅除以 B。L1 为元素均值。教师是初始预训练模型，始终 eval/no_grad；学生遵循官方 train 模式，因此 BiomedCLIP 文本编码器的训练 Dropout 会启用。

## 两阶段联邦流程（本项目适配）

1. 每个可见客户端从相同预训练权重出发，双塔所有候选参数训练1个本地 epoch；独立 AdamW，cosine 周期为 `search_epochs × len(local_loader)`。
2. 对每个候选张量计算 `mean(1 / (sqrt(exp_avg_sq) + 1e-4))`，不做 Adam 二阶矩 bias correction。分数越大越优先。
3. 上传每张量一个FP32标量；服务器按可见客户端训练样本数 `n_i / sum(n_j)` 平均**分数**，每层选最大的6个。不是先平均二阶矩后再取倒数，也不是让客户端各自选择不同集合。
4. 下发统一选择索引。丢弃选择训练的权重和优化器状态，从预训练初始化重新开始；阶段2重新设置实验随机种子，符合官方两次加载模型及重新设置种子的行为。
5. 每轮各客户端只更新选中的参数；服务器按训练样本量加权 FedAvg，广播这些参数。冻结参数、类别token、教师模型均不聚合；私有可训练参数不存在。

选择索引表示在固定候选列表中的 int64 位置。初始化骨干已有本地副本，阶段切换可本地恢复，因此不额外发送整模型。当前实现为集中模拟，通信是逻辑 payload 字节估算，并非实测网络流量。

阶段2每个客户端保留自己的 AdamW 状态，聚合后不重新初始化。cosine 的总更新次数为 `iters × wk_iters × len(local_loader)`，所以不同数据量客户端每轮都处于相同相对训练进度。保持官方按优化步退火的形式，同时将集中式30 epoch的预算替换为联邦200轮预算。早停时不重新缩放日程。

留出客户端从未用于选择、损失、训练、分数加权、聚合和checkpoint选择。没有私有参数，因此按聚合广播后的 P 定义，G=P 是预期行为。U仅用于报告；选模仍为可见验证集的 `X=(G_val+P_val)/2`。

## 效率、记录及恢复

- 主表 Params 是阶段2选中的原参数数目，百分比分母固定完整 BiomedCLIP；初始化配置中的零个 active 参数表示尚未执行数据驱动选择，不能用来报告最终 Params。
- `_algorithm_rounds.jsonl` 第一个记录包含候选参数量、各客户端每个搜索 epoch 的总损失/分项、batch/样本数、耗时、全部选择分数和选中参数名。后续每轮记录选择集合及学习率步数。
- 选择阶段是 **额外成本**，不计为200轮中的一次训练聚合。报告为“1 selection phase + R federated rounds”；不能把整个流程描述为始终只训练所选参数。阶段1候选参数量和耗时单列；本项目没有估算 FLOPs。
- Comm 首轮额外计入每个可见客户端384个FP32分数上传、144个int64索引下发；此后只计144个选中张量的上下行，实际数值参数量依选择而变。排除初始骨干分发、集中评估分发、指标及网络协议开销。
- Memory 纳入选择阶段的双塔训练/AdamW状态及冻结教师。教师只保留一份模拟副本，但统计为每个客户端部署所需；驻留参数统计包含教师，训练参数统计不包含教师。
- 最新 checkpoint 每10轮，最佳checkpoint按验证X严格新高保存；早停eval5/patience8/min50沿用主协议。保存选择集合、分数、训练记录、客户端AdamW和cosine状态、随机状态及累计效率统计。兼容恢复不重新执行选择；不接受不同K、损失系数、数据量或日程的checkpoint。
- 四个启动脚本均开启详细记录，包括配置、源码快照、训练loss、评估G/P/U/O、图像和权重。`clipast`属于当前13方法的Selective/U项，包含在`all`中，也可单独运行，汇总名称保留†。

## 运行

```bash
CLIP_DATA_ROOT=/data/zlh/datasets \
CLIP_SAVE_DIR=./CLIP_new/ISIC_AST \
bash tools/clip/run_isic_legacy_benchmark.sh 0 clipast all
```

`all` 可替换为单个留出客户端编号，其他三个数据集使用对应原有脚本。直接 Python 可用 `--alg clipast` 自动选择正确模型和优化器参数；加 `--record_details --checkpoint_every 10` 获得与启动脚本相同的记录策略。

## 验证

`python -m unittest tests.test_clip_ast tests.test_launcher_protocol -v` 检查官方选择与训练数值、QKV等价性、冻结边界、双塔梯度、加权聚合、留出隔离、BACC、异构类别、两阶段成本、完整入口记录与断点恢复。

2026-09-24：通过68项AST与公共协议/效率/指标/入口检查，以及真实缓存BiomedCLIP的两轮BF16 GPU测试（合成图像、2个可见客户端、1个留出客户端；不是正式性能实验）。真实模型识别24层×16=384个候选张量，选择24×6=144个。该测试选中116,877,312个参数；这只说明选择结果可能包含大矩阵，不能把这个数字用于正式数据集主表。各折应报告实际选择结果。

可选GPU测试命令：`CUDA_VISIBLE_DEVICES=3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CLIP_AST_REAL_SMOKE=1 OMP_NUM_THREADS=4 python -m unittest tests.test_clip_ast.CLIPASTRealModelTests -v`。普通测试默认跳过真实模型测试，不会下载权重或自动使用GPU训练。
