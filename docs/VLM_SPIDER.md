# FedAvg + SPIDER‡（VLM）

本项目新增独立算法 `spider_vlm`。这是将 ICML 2025 SPIDER 的本地更新机制接入 FedAvg 的联邦适配，不应宣称原论文直接提出了该联邦算法。未运行完整 7B 正式实验，不能据此声称提升了未见域性能。

## 核查来源

- 论文：`/data/zlh/thesis/VLM/FedAvg + SPIDER‡.pdf`，正文 §3.2、§4.1，附录 Algorithm 1。
- 官方仓库：`/data/zlh/code/VLM/SPIDER`，commit `197c93454560095ed357e1ebb318c7b2022921fc`。
- `Code/train/SPIDER.py:422` 固定初始权重与重要性；`:502` Adam 更新；`:510` 有符号梯度累加；`:525` 软掩码及非零均值重缩放；`:561` 与固定锚点混合；`:652` 重要性计算。
- `Code/train/train.py:69` 的 `TrainingArguments`、`:926` 的候选训练范围；`Code/train/llava_trainer.py:153` 的 AdamW 参数分组。
- 用户指定的重构 PDF 第35–40页截图：末两层候选、普通样本加权 FedAvg、始终不变的初始 LLaVA-Med 锚点。第40页末尾另列出完整 Mistral block 内参数池；本实现按第36–39页明确给出的最后两层方案，保留这些层内部的全部原始参数。

## 参数位置与逐步更新

默认候选为 `model.mm_projector.*` 与 `model.layers.30/31.*`，包括后两层 Attention Q/K/V/O、MLP gate/up/down、两个 RMSNorm 的原始参数。CLIP、前30个 Decoder Blocks、token embedding、最终 RMSNorm、lm_head 全部冻结。没有新增 LoRA、Adapter 或 Prompt。

Projector 的全部参数都参与求梯度和优化；依照官方实现，SPIDER 软掩码也作用于 Projector。“完整 Projector 训练”在这里表示其全部参数进入候选池，不表示跳过 SPIDER 的更新规则。

每个客户端每一轮从广播模型开始，执行完整本地1个 epoch：

1. 用回答 token 的 causal CE 计算梯度，按全候选梯度范数裁剪至1。
2. 累加有符号梯度 `s ← s + grad`。对每个参数张量分别计算 `I = sigmoid(zscore(abs(w0)))`、`G = sigmoid(zscore(abs(s)))`。
3. 在 `G>I` 处令 `M=G/(G+I)`，其余为0；`M ← min(1, M / mean(M[M!=0]))`，全零掩码直接保持0。
4. 先执行 AdamW，再执行 `w ← M*w_updated + (1-M)*w0`，每个优化器 step 都执行。

`w0` 是初始 LLaVA-Med checkpoint 的候选权重，在所有联邦轮中固定，绝不替换为当前轮全局权重。BF16 前向保持非量化；FP32 master 参数在本地 epoch 内持续保留，Adam 一阶/二阶矩、累计梯度与掩码均为 FP32，避免每个 step 舍入后再重建 master 导致小更新丢失。

源码 `calculate_rank` 使用 `torch.std()` 的样本标准差，并将全零输入映射为0。对于非零常数张量（例如初始 RMSNorm）或单元素张量，源代码可能产生 NaN；本实现将其标准化偏差设为0，重要性为0.5。这是数值修复，其余非退化输入及掩码与源码公式一致。

## 默认超参数及来源边界

| 项目 | 本实现默认 | 来源 |
|---|---|---|
| 候选 Decoder Blocks | 最后2层 | 论文 §4.1、重构截图 |
| LLM / Projector LR | 2e-4 / 2e-5 | 论文 §4.1；仓库支持独立 projector LR |
| Optimizer | PyTorch AdamW | 发布 `TrainingArguments.optim` |
| betas / epsilon | (0.9, 0.999) / 1e-8 | 继承 Hugging Face TrainingArguments 默认值 |
| weight decay | 0 | 同上；若覆盖则 bias/norm 不做 decay |
| 梯度裁剪 | 全候选 L2 norm=1 | 同上与 SPIDER 训练循环 |
| 调度 / warmup | linear / 0 | 继承的默认值；仓库未发布实验启动脚本 |
| 梯度重要性 | 有符号梯度求和 | 发布代码；论文描述为0.85动量，与源码不同 |
| Batch | 16 | 论文及当前 benchmark |
| 训练预算 | 最多200轮，每轮1本地epoch | 当前联邦 benchmark；论文集中式预算是5 epochs |

不能把缺失的官方启动脚本内容当作已核实配置：本文明确使用论文给出的两组 LR，以及公开 Python 代码可见/继承的默认值，未擅自套用其他 LLaVA 脚本的 cosine+3% warmup。

联邦生命周期是适配选择：每个客户端每一通信轮新建 AdamW 和梯度累加器，轮内连续使用；预训练锚点永久固定。调度按每个客户端累计更新数计算，horizon=`iters × len(local_train_loader)`；不会每轮重复 warmup 或在第5个epoch后提前归零。`--spider_scheduler`、`--warmup_ratio` 等覆盖会记录在配置并影响恢复指纹。

## 聚合、评估与效率

每个候选张量（包括恢复成预训练值的坐标）都按可见训练 QA 数 `n_k/Σn_j` 聚合。服务器不聚合掩码，不按掩码支持集重新归一化，不做额外锚点混合。聚合结果广播给所有客户端。没有私有模型参数，广播后 G/P 使用同一模型；VQA-RAD 仅用于 U 推理，不参与掩码、训练或选模。继续沿用可见验证 `X=(G_val+P_val)/2` 选 checkpoint 和 normalized exact match 指标。

Mistral-7B 默认候选共457,203,712参数（两个完整Block共436,224,000，Projector共20,979,712）。Params 报告完整候选求梯度/优化器预算，分母是完整 VLM；不能将非零软掩码数量冒充可训练参数量。每轮记录各张量最后一步的非零掩码数量与平均权重，便于另外分析实际分配。

通信按稠密候选 BF16 张量上下行计算：每客户端单向914,407,424字节；不以掩码稀疏度虚报压缩收益。源码也没有在这里实现物理裁剪，整个冻结骨干仍需前向/梯度传递。显存峰值测量包含 FP32 masters、Adam 状态、锚点、重要性及累积梯度；没有承诺24GB显卡可运行。

checkpoint 保存候选服务器/广播客户端权重、固定预训练锚点、完成轮数、batch数、RNG、效率记录和完整 recipe。优化器和梯度和在轮边界按声明重置，因此无需存储这两类已结束的本地状态；不支持中途 batch 级恢复。恢复会检查锚点、参数集合、形状、dtype、超参数和调度进度，避免接着旧算法或另一初始化继续训练。

## 入口、记录与验证

```bash
VLM_PYTHON=/home/zhuanglinhao/miniconda3/envs/llava-med/bin/python \
  bash run_vlm_benchmark.sh 0 spider_vlm
```

可通过 `VLM_SAVE_DIR`、`VLM_DATA_ROOT`、`VLM_MODEL`、`VLM_SEED` 指定路径及种子。默认200轮、本地epoch1、batch16、每5轮验证、patience8、最少50轮。统一入口保存最佳和最新权重、loss/指标记录、`*_config.json` 和 `*_algorithm_rounds.jsonl`；mask统计、分组学习率和通信记录均包含其中。

CPU回归测试覆盖：发布公式逐步数值对照、常数RMSNorm数值修复、有符号累加、FP32 master与BF16回写、冻结/梯度范围、样本加权聚合、广播后G=P、稠密通信统计、不可变锚点和FP32/BF16断点精确恢复。另用真实微型CLIP+Mistral/LLaVA验证激活重计算、训练梯度、联邦广播和自回归生成。完整7B的性能、显存及耗时仍需正式实验测量。
