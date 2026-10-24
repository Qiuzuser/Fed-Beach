# SAM TRIP-SAM† 核对

当前Nuclei双骨干实验以 [统一Prompt框架](SAM_UNIFIED_PROMPT.md) 为准：Adam 1e-4跨轮保留状态、有效长度8、单通道5参数细胞核头。下文原优化器及旧参数预算用于 `--recipe legacy` 溯源。

本方法是 TRIP（Gong et al., *Token-Level Prompt Mixture with Parameter-Free Routing for Federated Domain Generalization*, arXiv:2504.21063）迁移到零提示 SAM 的版本（`--alg trip_sam`），是 Prompt 范式中面向未见域泛化的方法。
† 表示这是适配：TRIP 原为 CLIP 文本 prompt 的分类；这里改为联邦训练的 SAM 分割，prompt 的位置与 [FedVPT-SAM†](SAM_FedVPT.md)、[FedPGP-SAM†](SAM_FedPGP.md) 相同（按 PTSAM），去偏损失的教师改为冻结的零提示 SAM。

零提示、IoU 预测头冻结、数据划分、指标、选模早停与 [FedAvg 全参数](SAM_FedAvg.md) 相同。

## 依据

- **TRIP 论文**：`archive/reference/SAM/thesis/Prompt/TRIP-SAM†.pdf`（arXiv:2504.21063v1）。
  - §IV.A–B：每张图的视觉 token 做容量约束聚类，簇与固定的正交键做 OT（Hungarian）一对一匹配；
  - 式 (8)：专家按分到的 token 占比加权求和，得到本图的 prompt；
  - 式 (11)–(12)：交叉熵加 β·KL(零样本 CLIP ‖ 本地 prompt)；
  - 式 (13)、Algorithm 1：各专家按客户端样本数 FedAvg；
  - §V.C：lr 4e-4、β=0.8、batch 16、15 轮、每轮 1 个本地 epoch，训练容量系数 1.0、推理 2.0；
  - 表 V：去掉 KL 项后三个数据集分别下降 0.24、0.22、0.31 个百分点。
- **TRIP 官方仓库**：[GongShuai8210/TRIP](https://github.com/GongShuai8210/TRIP)，commit `7ddd1e5f0a720490f39f6d98f0ebbd2628d1b0bc`，本地位于 `archive/reference/SAM/code/Prompt/TRIP`。
  - `train.sh`：8 个专家 × 32 个 token，AdamW，lr 5e-4，wd 0.01，eps 1e-7，gamma 0.8，训练/推理容量系数 1.0/2.0，batch 16，15 轮；
  - `methods/FedMoeP_NR_cos.py`：betas (0.9, 0.98)；每轮为每个客户端新建 AdamW，第 r 轮（从 0 起）学习率为 lr×gamma^r；`schedulers` 全为 0，命令行的 warmup 参数并未生效；`communication` 按客户端数据量加权聚合；验证用 Beta 加权的历史平均模型；`alpha` 默认 1.0，train.sh 未改；
  - `nets/coop2_NR_data.py`：专家 N(0, 0.02) 初始化，路由键 `nn.init.orthogonal_`（M×768），本图 prompt 为加权求和；损失 `CE + alpha·(-tea_prob·log_softmax(logits/T)·T²)`，T=1，教师为零样本 CLIP；
  - `utils/generate_weights_multi.py`：路由 token 为最后一个视觉 Transformer 层的输出（含 CLS，共 197 个，ln_post 之前）；`balanced_kmeans_lagrangian` 最多 100 次迭代，eta 1e-4，tol 1e-4，空簇用最远点重置；与键的余弦代价做 Hungarian 匹配，权重为各簇 token 数占比；训练、推理两种容量的权重预先算好。
- **本综述的 CLIP、VLM 版 TRIP**：[CLIP 说明](CLIP_TRIP.md)、[VLM 说明](VLM_TRIP.md)。SAM 版沿用其中的共同选择：路由函数共用 `network/common/trip_routing.py`（已与官方函数逐项对照），专家独立存储，不用历史平均模型，学习率逐轮乘 0.8 而不拉伸到 200 轮。
- **PTSAM**（Piater et al., CVPRW 2025）：决定 prompt 放在 SAM 的哪里，同 FedVPT-SAM†。

## Prompt 专家与路由（`network/SAM/sam_trip.py`）

- **位置**：与 FedVPT-SAM† 相同。编码器 12 层与解码器输入端各一组 prompt，编码器 prompt 与图像 token 一起经过 norm1 和冻结的 qkv，同一张图的各窗口共享；解码器 prompt 接在输入 token 序列末尾，保留输出 token 与 no_mask_embed；SAM 三个组件冻结。
- **专家**：每组 prompt 换成 4 个专家，每个 2 个 token（编码器 2×768，解码器 2×256），独立用 N(0, 0.02) 初始化。
  - 4×2 为用户定的预算，每组共 8 个向量，与 FedVPT、FedPGP 每组 8 个 prompt 的参数量相同；
  - 按式 (8) 把专家加权求和，每层实际插入 2 个 token，而不是 8 个；
  - 官方 `ParameterList` 重复包装同一张量，各专家实际共用存储；这里与 CLIP、VLM 版一样改为独立存储。
- **路由**（无可训练参数）：
  - 路由 token：不加 prompt 的冻结编码器最后一个 block 的输出，neck 之前，每张图 64×64=4096 个 768 维 token，对应官方 ln_post 之前的视觉 token（SAM 没有 CLS）；
  - 每张图做容量约束聚类（4 个簇，最多 100 次迭代，eta 1e-4，tol 1e-4），初始中心由实验 seed 决定，与 batch、客户端顺序无关；
  - 簇中心与 4 个固定正交键（由实验 seed 生成，4×768）按余弦代价做 Hungarian 一对一匹配，专家权重为匹配到的簇保留的 token 数占比；
  - 训练用容量系数 1（每簇最多 1024 个 token，超出的丢弃），评估用 2；
  - 13 组 prompt 共用同一张图的一组权重。
- **缓存与计算位置**：路由和教师只依赖图像和冻结的 SAM，按图像内容的指纹缓存。每张图第一次出现时做一次不加 prompt 的前向，之后的轮次和评估直接复用。
  - 指纹：图像的 FP32 位模式拆成高、低 16 位，与 4 组固定随机整数做 int64 内积，在 GPU 上算，结果完全确定；两张不同图像指纹相同的概率不超过 2^-60。
  - 4096 个 token 的聚类在这台机器的 CPU 上每张图要 10 秒以上，所以在图像所在的 GPU 上做（约 0.5 秒）；在真实 SAM token 上与 CPU 结果一致（权重到小数点后 4 位相同）。
  - 教师掩码缓存在 CPU 内存，每张训练图 1 MiB，每折约 1.4–2.3 GiB；命中缓存时不做 CPU 上的张量运算（这台机器负载很高，CPU 上拼接几 MB 的张量就要几百毫秒）。

## 损失

```text
L = Dice+BCE(学生的两类 logits) + α · mean_{像素, 掩码} BCE(学生掩码 logits / T, σ(教师掩码 logits / T)) · T²，α = 1，T = 1
```

- 官方的去偏项是以零样本 CLIP 的类别概率为软目标的交叉熵，等于 KL(教师‖学生) 加教师熵。
- SAM 没有类别级的零样本预测。这里的教师是不加 prompt 的冻结零提示 SAM，取解码器输出的 4 个 256×256 掩码 logits（输出头之前）；学生是加了专家 prompt 的同一组 4 个掩码。
- 每个像素的每个掩码是一个二分类，上式就是官方公式在两类 logits (m, 0) 上的写法（测试中逐元素对照）：同一方向的 KL 加教师熵，对全部像素与掩码取平均。
- 教师不需要梯度，梯度只经学生传给专家和输出头。`*_rounds.jsonl` 记录分割损失、去偏项（`anchor`），以及去掉教师熵后的 KL（`anchor_kl`）。

## 实际配置

| 参数 | 值 | 来源 |
|---|---|---|
| 专家数 × 每个专家的 token 数 | 4 × 2（每组 8 个向量；编码器 768 维 × 12 层，解码器 256 维） | 用户定，与 Prompt 范式每组 8 个的预算一致；官方为 8 × 32 |
| 专家初始化 / 路由键 | N(0, 0.02)，独立存储 / 正交，由实验 seed 生成 | 官方 |
| 路由 | 最后一个 block 的 token，容量约束聚类，Hungarian 匹配；训练容量系数 1，推理 2 | 官方 |
| 去偏项 | α=1，T=1，教师为冻结的零提示 SAM 的 4 个掩码 | 官方 alpha、T；教师为适配 |
| 优化器 | AdamW，lr=5e-4，betas=(0.9, 0.98)，eps=1e-7，wd=0.01；专家与输出头一起优化 | train.sh 与官方入口 |
| 学习率日程 | 第 r 轮（从 0 起）为 5e-4×0.8^r，按轮更新；无 warmup、无梯度裁剪 | 官方实际生效的设置 |
| 优化器状态 | 每个客户端每轮新建 | 官方，与其他 SAM 方法一致 |
| 聚合 | 各层各专家、输出头按可见客户端训练样本数加权平均后广播，P=G | 官方 communication、论文式 (13) |
| 评估模型 | 实际聚合并广播的专家，不用历史平均模型 | 与本综述 CLIP、VLM 版相同 |
| 精度 / batch / 轮数 / 损失 | FP32（关 TF32）/ 4 / 最多 200 轮，每轮 1 个本地 epoch / Dice+BCE 加去偏项 | 本 benchmark（官方为 AMP、batch 16、15 轮、分类交叉熵） |

### 取值说明

- **超参数按代码，不按论文正文**：论文 §V.C 写 lr 4e-4、β=0.8，发布的 train.sh 与入口实际为 lr 5e-4、alpha 1；按用户要求取代码实际生效的值。gamma=0.8 是学习率的逐轮衰减系数，不是损失系数。
- **学习率衰减很快**：官方共 15 轮。这里不把日程拉伸到 200 轮，第 11 轮学习率约为初值的 11%，第 31 轮约为 0.12%，之后基本不再更新。早停最早在第 50 轮之后发生，所以后面的轮次主要是在按协议等待早停。改 gamma 属于新的配置，会改变续训指纹。
- **去偏项的教师**：零提示 SAM 的掩码与 OD/OC 没有对应关系，把学生的掩码拉向它可能牵制分割；这是 TRIP 用基础模型的零样本预测做锚点的设计在 SAM 上的直接对应，与本综述 VLM 版（教师为不加 soft prompt 的冻结基座）和 FedPGP-SAM†（参考为不加 prompt 的冻结 SAM）的做法一致。如需去掉，设 `--trip_alpha 0`（不再计算教师），但那就不再是完整的 TRIP。
- **插入的 token 数**：每层只插入 2 个混合后的 token，比 FedVPT、FedPGP 的 8 个少；三者的可训练参数量相同。

## 效率

- **Params**：75,786（编码器专家 73,728，解码器专家 2,048，输出头 10），显示为 0.076M(0.08%)，与 FedVPT-SAM† 相同。路由键是固定的 buffer，不计入。
- **通信**：每轮每个可见客户端上传、下载全部专家与输出头，约 0.29 MiB；三个可见客户端每轮约 1.73 MiB，与 FedVPT-SAM† 相同。路由键与冻结的 SAM 一样只在开始时分发一次，不计入每轮通信。
- **显存**：GPU 冒烟测试（3 轮，真实 SAM 权重，batch 4）中客户端训练峰值为 29.15 GiB，同一张卡上 FedVPT-SAM† 为 29.25 GiB。不加 prompt 的前向在不求梯度时做，不增加峰值。
- **耗时**：
  - 每张图第一次出现时多一次不加 prompt 的前向和 GPU 上的聚类，第一轮训练因此多约 15–30 分钟（每折 1,417–2,296 张训练图），第一次评估多约 5–20 分钟；
  - 之后全部命中缓存，在同一张（与其他任务共用的）卡上交替测单步，TRIP-SAM† 约 1.93 秒，FedVPT-SAM† 为 1.69–1.97 秒，基本相同。

## 输出与运行

结果写在 `result/SAM/trip_sam/`，文件与其他 SAM 方法相同。

```bash
SAM_PYTHON=/public/xingyuezhao/miniconda3/envs/fedfms/bin/python \
bash run_sam_benchmark.sh <GPU_IDS> trip_sam all
```

## 验证

`tests/test_sam_trip.py`：
- **每张图一组 prompt**：成批计算时，每张图的 block 输出与单独用本图 prompt 计算的结果一致（窗口注意力和全局注意力都对照过）；共享一组 prompt 时新旧两种写法逐元素相同。
- **专家与可训练范围**：只有各组专家和输出头可训练；路由键行正交，只由实验 seed 决定；真实 ViT-B 结构下共 75,786 个可训练参数。
- **路由**：
  - 共享聚类函数（加了 device 参数后）在 CPU 上与本地官方源码的 `balanced_kmeans_lagrangian` 逐元素相同（3 个 seed × 2 种容量）；
  - 模型给出的权重与直接对冻结编码器最后一个 block 的 token 调用共享路由函数的结果一致，训练用容量系数 1、评估用 2；同一张图的路由与所在 batch 无关。
- **教师与学生**：教师与冻结的零提示 SAM 解码器输出的 4 个掩码一致，解码器此时不加 token；学生解码器收到的正是按本图权重混合的专家。
- **缓存**：同一张图在不同 batch、不同位置的指纹相同，只改一个像素的最后一位指纹就不同；第二次前向不再聚类，也不再做不加 prompt 的前向，结果不变。
- **梯度**：所有专家和输出头都拿到梯度，冻结参数没有梯度。
- **去偏项**：与官方软目标交叉熵在两类 logits 上的值一致；KL 部分非负，学生等于教师时为 0。
- **配方与联邦**：AdamW 参数；第 r 轮学习率为 lr×0.8^r；专家与输出头按样本数 3:1 加权聚合；通信为全部可训练参数；P=G；α=0 时不计算教师。
- **主循环**：最佳轮保存与早停分开（与 `tests/test_sam_main.py` 共用同一组断言）；中断后续训与一次跑完的结果一致；每轮记录的损失分量之和等于训练损失。
- **配置**：TRIP 参数进入续训指纹；其他方法的指纹不受影响。
