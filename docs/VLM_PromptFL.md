> 本文保留legacy实现与来源说明；当前双骨干v2配置、优化器和选模规则以[统一框架](VLM_UNIFIED_PROMPT.md)为准。

# PromptFL-LLaVA†：输入 Soft Prompt 与官方训练配方

方法入口为 `promptfl_vlm`。原有微调位置符合本项目要求，但优化器、初始化、调度及断点状态存在偏差；现已修正。† 表示将 PromptFL 的 CLIP 分类算法适配到 LLaVA-Med 生成式 VQA，原 PromptFL 论文没有提出这个 LLaVA 版本。

## 依据及修正

- 论文：`/data/zlh/thesis/CLIP/PromptFL.pdf`，实验部分明确 SGD、lr=0.001。
- 官方仓库：`/data/zlh/code/CLIP/PromptFL`，`PEILab-Federated-Learning/PromptFL`，commit `da401e7896d2df5e4a794a58f37d108c5d05237b`。
- `trainers/promptfl.py:PromptLearner`：通用16个context向量，随机 Normal(mean=0,std=0.02)；只优化 PromptLearner。采用官方 README 的 generic context 设置，而非 class-specific context。
- `configs/trainers/CoOp/vit_b16_ep50.yaml`：SGD、lr=0.001、cosine、1 epoch constant warmup，warmup lr=1e-5。文件名虽含 ep50，内容的 MAX_EPOCH 实际为5。
- `Dassl/dassl/config/defaults.py` 和 `optim/optimizer.py`：momentum=0.9、weight_decay=5e-4、dampening=0、nesterov=False。
- `Dassl/dassl/optim/lr_scheduler.py`：warmup结束后重新计算余弦时钟，WARMUP_RECOUNT=True；训练器在每个本地epoch结束时推进调度器。
- `utils.py:average_weights`：对客户端等权平均，不按样本数加权。

| 核查项目 | 原实现 | 修正后 |
|---|---|---|
| 训练参数位置 | 仅 LLM 输入 Prompt，三部分基座冻结 | 保留，增加严格范围及权重加载检查 |
| 初始化 | 词嵌入均值 + Normal噪声 | 官方零均值 Normal(0.02) |
| 优化器 | 通用 AdamW | SGD，使用上述官方参数，无梯度裁剪 |
| 直接 Python 入口默认 lr | 2e-4；shell 为1e-3 | 两个入口均为1e-3 |
| 学习率日程 | 无 | 每客户端首epoch warmup，之后逐epoch cosine |
| 客户端状态 | 空状态可能继承同GPU前一客户端动量；未保存训练状态 | 独立SGD状态、调度、RNG，跨轮保存与恢复 |
| 冻结模型模式 | 整个模型 train() | 冻结层 eval；保留 Prompt 梯度和激活重算 |
| 聚合 | 等权平均 | 保留官方等权，只聚合当前轮 Prompt |

官方快照的入口有 `PrompFL` 拼写、`TRAINER.PROMPTFL` 与训练器读取的 `TRAINER.COOP`、脚本配置目录名称不一致等问题。本项目依据实际训练器、CoOp ViT配置、Dassl默认值及论文，未照搬这些入口错误。官方原型还串行复用同一 local_trainer，并复用轮外 local_weights 列表；本实现为各客户端独立状态、仅聚合当前轮，不能称与有状态串用问题的原型逐位一致。

## 微调位置与精度

冻结 CLIP Vision Encoder、完整 `mm_projector` 和全部 Mistral 原始参数，包括 token embedding、各层 attention/FFN/norm、lm_head。仅新增并训练一个 `prompt_embeddings` 参数，默认 shape=(16,4096)，即65,536个参数（0.065536M）。

先按 LLaVA 原流程将图像 token 替换为 CLIP + Projector 得到的视觉特征，再在送入 LLM 前拼接连续 Prompt：

```text
[soft_1 ... soft_16] [原始 BOS / 图像特征 / 问题与指令 / 回答]
```

Prompt 对所有图像/问题共享；没有深层提示、每层KV prefix、视觉Prompt、可训练投影或个性化私有参数。回答 token 使用因果交叉熵，Prompt、图像、问题、指令与padding位置均不承担标签监督。Prompt位置在整个原始序列之前；这是明确的 LLM 输入适配，不能把原 CLIP 的类别词 `front/middle/end` 配置直接等同于这里的序列布局。

模型非量化，冻结基座及前向为 BF16；Soft Prompt 主参数和 SGD momentum 保留 FP32，拼接时可微地转换到输入 embedding 的 BF16。这样首epoch的1e-5等小更新可以累积，不会每一步都在 BF16 参数写回时舍入消失。它是混合精度微调，不是声称每个可训练张量都以 BF16 保存；通信按实际 FP32 Prompt 统计。

冻结层保持 eval，前向仍允许对输入求导。为保留 Transformers 的 gradient checkpointing，只开启 MistralModel 外层的 checkpoint 调度标志，内部 Decoder layers、Attention、Projector、CLIP 均保持 eval；因此包括 functional attention dropout 在内的冻结层随机性关闭，同时仍可激活重算。生成时整个模型 eval。

训练和推理使用同一套 Prompt。生成第一步传入拼接后的 `inputs_embeds`，后续逐token使用其KV cache；不会丢弃Prompt或每步重复插入。真实 LLaVA 小模型已对照不使用cache、每步完整重算前缀的贪心结果。

## 日程、聚合与评估

项目预算保持最多200轮、每轮1完整本地epoch、batch16。官方少样本分类数据、batch32和本地5epoch预算未迁入VQA；图像仍按 LLaVA 官方 processor 处理，不照搬 CLIP 分类的随机裁剪。

令 T=200（预设总本地epoch数），第e个本地epoch使用：

```text
e=1:  lr=1e-5
e>=2: lr=0.001 * [1 + cos(pi * (e-2) / T)] / 2
```

首epoch为常数warmup，第2个epoch回到基础lr；每epoch结束推进一次，不能每batch推进或随其他客户端训练推进。保持官方warmup后重启余弦时钟语义，故第200轮的lr并非恰好0。早停不改变原定T。CLI `--warmup_ratio 0` 表示不使用全参数方法的比例warmup；PromptFL仍有自己的1 epoch warmup，由 `--prompt_warmup_lr` 指定其学习率。

所有客户端共享相同初始化。每轮仅对六个可见SLAKE客户端当轮Prompt作等权平均，再广播相同Prompt；样本量不同时仍等权，与官方一致。客户端SGD动量不上传、不聚合，独立跨轮保留。聚合广播后没有私有模型参数，因此在相同测试数据上G=P。VQA-RAD只用于U，不参与训练、调参或选模；SLAKE保留中英文。

normalized EM-ACC、O=(G+P+U)/3、验证X严格新高选模、独立min_delta早停、每5轮评估、patience8、最少50轮等现有协议保留。

## 记录、恢复与运行

完整配方写入终端、结果文件和checkpoint。checkpoint包含服务器/客户端Prompt、各客户端SGD动量、epoch调度、Torch CPU/CUDA/NumPy/Python随机状态及既有选模和效率状态。恢复指纹包含初始化/模式版本、n_prompt、优化配置、调度周期、训练问答数量；旧AdamW或缺失完整状态的checkpoint不能直接续训。参数键必须只有 `prompt_embeddings`，形状必须一致；CPU快照也独立复制，防止被之后的训练覆盖。

默认每10轮保存 `_last.pth`，正常结束或早停时补存；每5轮及最后预算轮评估，验证X创新高保存最佳 `.pth`。每轮loss、最终loss图、评估CSV与结果文本沿用VLM入口。重复相同配置和目录可续训；不同配方应使用新目录，避免混用旧结果。RNG恢复不保证多GPU并发调度下逐位复现。

每个客户端每轮Prompt单向传输为 `16×4096×4=262,144 bytes`（256 KiB），上下行合计512 KiB。记录累计到实际停止轮；基座初始化分发、本地checkpoint写盘、生成通信不计入该训练通信口径。Memory为各客户端训练阶段PyTorch peak allocated的最大值，仍包含冻结模型与激活，不应把“小Prompt参数量”理解为“不需要7B基座显存”。

```bash
# 当前原生统一配方；仅打印计划。完整用法见VLM_LAUNCHERS.md
bash run_llava_med_benchmark.sh 0 promptfl_vlm all --plan_only
```

使用已配置的LLaVA-Med环境，或通过 `VLM_PYTHON` 指定解释器。还可设置 `VLM_MODEL`、`VLM_DATA_ROOT`、`VLM_SEED`。此次修正未启动正式训练。

## 验证

`tests/test_vlm_promptfl.py` 覆盖：官方初始化、唯一可训练参数、Prompt拼接的精度/掩码/标签/梯度、独立快照、严格权重检查、等权聚合、双向通信、默认参数与指纹、逐客户端调度对照官方Dassl在T=5和T=200的整个序列、同GPU客户端动量隔离、连续训练与续训一致性。

`tests/test_vlm_promptfl_integration.py` 在真实 LLaVA-Mistral + CLIP 小模型上执行CPU FP32/BF16训练和生成：只有Prompt获得梯度并更新，所有基座权重无梯度且逐元素不变；冻结dropout关闭，梯度checkpoint确实被调用，变长batch标签/attention mask正确，cache生成与完整序列重算一致。这验证实现，不代表完整Mistral-7B的实验性能已复现。
