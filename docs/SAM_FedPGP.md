# SAM FedPGP-SAM† 核对

当前Nuclei双骨干实验以 [统一Prompt框架](SAM_UNIFIED_PROMPT.md) 为准：Adam 1e-4跨轮保留状态、有效长度8、单通道5参数细胞核头。下文原优化器及旧参数预算用于 `--recipe legacy` 溯源。

本方法是 FedPGP（Cui et al., *Harmonizing Generalization and Personalization in Federated Prompt Learning*, ICML 2024）迁移到零提示 SAM 的版本（`--alg fedpgp_sam`），是 Prompt 范式的个性化方法。
† 表示这是适配：FedPGP 原为 CLIP 文本 prompt 的少样本分类；这里改为联邦训练的 SAM 分割，prompt 的位置与 [FedVPT-SAM†](SAM_FedVPT.md) 相同（按 PTSAM），对比损失的表征改用解码器的 mask token。

零提示、IoU 预测头冻结、数据划分、指标、选模早停与 [FedAvg 全参数](SAM_FedAvg.md) 相同。

## 依据

- **FedPGP 论文**：`archive/reference/SAM/thesis/Prompt/FedPGP-SAM†.pdf`（ICML 2024）。
  - 个性化 prompt = 全局 prompt + 低秩适配项 U_i V_i，只有全局 prompt 上传聚合；
  - 对比损失以不带可学习 prompt 的 CLIP 特征和全局 prompt 的特征为正对、全局与个性化 prompt 的特征为负对；
  - 附录：base-to-novel 与留一域泛化都用各客户端的个性化 prompt 评估，留一域时对客户端取平均。
- **FedPGP 官方仓库**：[TianyuCuiOvO/FedPGP](https://github.com/TianyuCuiOvO/FedPGP)，commit `d43045b33f42beb192e8ac7b2da0222bf6cec3e6`，本地位于 `archive/reference/SAM/code/Prompt/FedPGP`。
  - `trainers/fedpgp.py` 的 `PromptLearner`：U（n_ctx×bottleneck）、V（bottleneck×512）、sigma（n_ctx×512）依次用 N(0, 0.02) 初始化，前向 `ctx = U V + sigma`；
  - `CustomCLIP.forward`：训练时另算不带可学习 context 的冻结文本特征 `text_features_0` 和只用 sigma 的 `text_features_sigma`，均归一化；
  - `FedPGP.forward_backward`：`loss = CE(output, label) + mu * CE(cat(cos(f_0, f_sigma), cos(f_sigma, f)) / temp, 0)`，两个可训练分支都反传梯度；
  - `federated_main.py`：默认 `bottleneck=4`、`mu=1`、`temp=0.5`、`lr=0.001`、`gamma=1`、`num_prompt=1`、`n_ctx=16`、`local_epoch=2`、`round=25`、batch 32；FedPGP 分支只把 `prompt_learner.sigma` 按客户端训练样本数加权平均（`fed_utils.average_weights`），U、V 留在各客户端，每轮用 sigma 加各自的 U、V 评估；
  - 入口默认的 `configs/trainers/PLOT/vit_b16.yaml` 与 Dassl 默认值：SGD，lr 0.001，`single_step`（`gamma=1`，即学习率不变），无 warmup，momentum 0.9，weight_decay 5e-4，dampening 0，nesterov False。
- **PTSAM**（Piater et al., CVPRW 2025）：决定 prompt 放在 SAM 的哪里，同 FedVPT-SAM†。
- **FedAvg**：sigma 与输出头的样本数加权聚合，与其他 SAM 方法相同。

## Prompt 的分解与位置（`network/SAM/sam_pgp.py`）

- **位置**：与 FedVPT-SAM† 完全相同，复用同一个 block 前向（`network/SAM/sam_vpt.py` 的 `prompted_block_forward`）：
  - 图像编码器 12 层各一组 8×768 的 prompt，在该层输入端与图像 token 一起经过 norm1 和冻结的 qkv，同层各窗口共享；
  - 掩码解码器输入 token 序列末尾接一组 8×256 的 prompt，保留输出 token 与 no_mask_embed；
  - SAM 的三个组件全部冻结。
- **分解**：每组 prompt = sigma + U V。
  - 编码器每层：sigma 8×768，U 8×4，V 4×768；解码器：sigma 8×256，U 8×4，V 4×256。
  - 官方只有一组文本 prompt，所以只有一个分解；这里 13 组 prompt 维度不同，各自分解。
  - 与官方相同，sigma、U、V 独立用 N(0, 0.02) 初始化，两个私有因子都非零。
- **三种前向模式**（`set_prompt_mode`）：
  - `personal`：sigma + U V，个性化分支，计算分割损失，也用于 P；
  - `global`：只用 sigma，全局分支，也用于 G、U；
  - `none`：不加任何 prompt，即冻结的零提示 SAM，作为对比损失的参考。

## 损失

```text
L = Dice+BCE(个性化分支的 logits) + μ · CE([cos(h_0, h_G), cos(h_G, h_k)] / T, 目标 0)，μ = 1，T = 0.5
```

- **表征**：SAM 没有文本端。这里取解码器双向 Transformer 输出的 4 个 mask token 嵌入（4×256），展平成每张图一个 1024 维向量。
  - 这 4 个嵌入经超网络 MLP 与图像特征相乘得到 4 个掩码，作用最接近 CLIP 里充当分类器权重的类别文本特征；
  - 官方对每个类别的文本特征算余弦，这里对每张图算余弦，交叉熵对 batch 取平均。
- **三路表征**：
  - h_0：`none` 模式，冻结 SAM，不需要梯度，对应官方不带可学习 context 的冻结文本特征；
  - h_G：`global` 模式，梯度传给 sigma；
  - h_k：`personal` 模式，梯度传给 sigma、U、V；分割损失的梯度还传给输出头。
- **两次反传**：对比项同时依赖 h_G 和 h_k，同时保留两路计算图会使激活显存约翻倍。实现中分两次反传：
  - 先在不求梯度的前向中取 h_0 和 h_k 的值；
  - 全局分支：对比项关于 h_G 的偏导（h_k 取当前值），反传后释放计算图；
  - 个性化分支：分割损失加对比项关于 h_k 的偏导（h_G 取当前值）。
  - 两次梯度之和与一次联合反传相等（测试中逐参数对照），显存与 FedVPT-SAM† 相同；代价是每步 4 次前向、2 次反传。

## 实际配置

| 参数 | 值 | 来源 |
|---|---|---|
| 每组 prompt 数 | 编码器 8（×12 层，768 维），解码器 8（256 维） | Prompt 范式各方法统一取 8（用户定，来自 PTSAM）；官方为 16 个文本 context token |
| 私有分解的秩 | 4 | 官方 `bottleneck` 默认值 |
| 初始化 | sigma、U、V 独立 N(0, 0.02) | 官方 |
| 对比损失 | μ=1，T=0.5 | 官方默认值 |
| 优化器 | SGD，lr=1e-3，momentum=0.9，wd=5e-4，dampening 0，nesterov False；sigma、U、V 与输出头一起优化 | 官方 PLOT 配置与 Dassl 默认值 |
| 学习率日程 / warmup / 梯度裁剪 | 常数 / 无 / 无 | `single_step` 配合 `gamma=1` |
| 优化器状态 | 每个客户端每轮新建 | SAM 各方法统一；官方串行复用同一个 trainer，动量在客户端之间混用 |
| 聚合 | sigma 与输出头按可见客户端训练样本数加权平均后广播；U、V 留在各客户端，不上传 | 官方只聚合 sigma；输出头是 SAM 新增的，随 sigma 共享 |
| 评估 | P：广播的 sigma 加本客户端的 U、V；G、U：sigma 与输出头 | 见下 |
| 精度 / batch / 轮数 / 损失 | FP32（关 TF32）/ 4 / 最多 200 轮，每轮 1 个本地 epoch / Dice+BCE 加对比项 | 本 benchmark（官方为 batch 32、每轮 2 个本地 epoch、25 轮、少样本分类） |

### 取值说明

- **学习率**：直接用官方的 1e-3，不按 batch 缩放，不调参，与 FedVPT-SAM† 的处理相同。官方 CLIP 的 logits 乘了 100 的 logit scale，SAM 的分割损失没有这个放大，所以同样的学习率下 prompt 的更新可能更慢；这一点只能从训练曲线判断，不据此改动官方取值。
- **输出头**：官方的可训练参数只有 sigma、U、V，私有的正好是 U、V。输出头是本 benchmark 给 SAM 加的，这里随 sigma 一起共享，使全局模型完整，不需要像 FedSA-LoRA-SAM† 那样在评估前另行上传；FedSA-LoRA 的输出头留在本地，是因为其官方配置把 classifier 列为本地参数。
- **G 与 U 的模型**：论文的留一域泛化用各客户端个性化模型在目标域上的平均。本 benchmark 的 U 统一用全局模型；FedPGP 的全局模型只含 sigma（论文的 global prompt）与输出头，不读取任何客户端的 U、V，与本综述 CLIP、VLM 版 FedPGP 相同。G 模型在训练中只通过对比项直接受约束，分割损失只作用于个性化分支，所以 G 可能明显低于 P，这是方法本身的设计。
- **每组 prompt 数**：Prompt 范式三个方法（G：FedVPT，P：FedPGP，U：TRIP）共用同一套 prompt 位置和数量，三列的差别只来自联邦算法。

## 效率

- **Params**：114,090，其中共享的 sigma 75,776（编码器 73,728，解码器 2,048）、私有的 U V 38,304（编码器 37,248，解码器 1,056）、输出头 10，显示为 0.1M(0.12%)。Params 含私有参数。
- **通信**：每轮每个可见客户端只上传、下载 sigma 与输出头（75,786 个 FP32 数，约 0.29 MiB）；三个可见客户端每轮约 1.73 MiB，与 FedVPT-SAM† 相同。U、V 不上传。
- **显存**：GPU 冒烟测试（3 轮，真实 SAM 权重，batch 4）中客户端训练峰值为 29.25 GiB，同一张卡上 FedVPT-SAM† 为 29.25 GiB。两次反传只保留一路计算图，峰值与单路前向的方法相同。
- **耗时**：在同一张（与其他任务共用的）卡上交替测单步，FedVPT-SAM† 约 2.0 秒，FedPGP-SAM† 约 5.5 秒，约为 2.7 倍：每步多了参考、不求梯度的个性化、全局三次前向和一次反传。按 FedAvg + LoRA 每轮约 7.4 分钟估计，每轮约 20 分钟。

## 输出与运行

结果写在 `result/SAM/fedpgp_sam/`，文件与其他 SAM 方法相同。`*_rounds.jsonl` 另记每个客户端每轮的分割损失、对比项，以及 cos(h_0, h_G)、cos(h_G, h_k) 的步均值。

```bash
SAM_PYTHON=/public/xingyuezhao/miniconda3/envs/fedfms/bin/python \
bash run_sam_benchmark.sh <GPU_IDS> fedpgp_sam all
```

## 验证

`tests/test_sam_pgp.py`：
- **分解与初始化**：只有 U、V、sigma 三个参数；`global` 为 sigma，`personal` 为 sigma + U V；初始化标准差 0.02。
- **三种前向模式**：`global` 模式的 block 与 FedVPT 的 block 前向一致；`none` 模式与未注入的冻结 SAM 输出一致，解码器不加 token；解码器收到的稀疏提示在 `global`、`personal` 模式下分别正是 sigma 与 sigma + U V；mask token 表征与原解码器的输出一致。
- **可训练范围**：只有各组 sigma、U、V 和输出头可训练；真实 ViT-B 结构下共 114,090 个参数，私有 38,304 个。
- **对比项**：与官方写法（特征归一化、`CosineSimilarity`、除以温度、对第 0 类做交叉熵）的值一致。
- **两次反传**：在缩小的 SAM 上，与同时保留两路计算图的一次联合反传相比，损失值相同，每个可训练参数的梯度逐元素一致且非零。
- **联邦**：SGD 配方；sigma 与输出头按样本数 3:1 加权聚合，U、V 留在各客户端且彼此不同；通信只含 sigma 与输出头；全局模型对任何 U、V 的改动都不敏感；P 使用广播的 sigma 加本客户端的 U、V；状态保存与恢复包括各客户端的 U、V。
- **主循环**：最佳轮保存与早停分开（与 `tests/test_sam_main.py` 共用同一组断言）；P 与 G 分别评估；每轮记录的损失分量之和等于训练损失；中断后续训与一次跑完的结果一致。
- **配置**：FedPGP 参数进入续训指纹；其他方法的指纹不受影响。
