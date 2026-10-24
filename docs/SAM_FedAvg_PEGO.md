# SAM FedAvg + PEGO-SAM† 核对

本方法是 PEGO（Hu et al., *Learn to Preserve and Diversify: Parameter-Efficient Group with Orthogonal
Regularization for Domain Generalization*, ECCV 2024）迁移到联邦零提示 SAM 的版本（`--alg fedpego_sam`）。
† 表示这是对原方法的适配，不是原样复现：原方法是集中式训练、CLIP ViT 分类的领域泛化方法；这里改成 FedAvg 联邦训练的 SAM 分割，LoRA 组也加到了掩码解码器上。

LoRA 组的插入位置与 [FedAvg + LoRA](SAM_FedAvg_LoRA.md) 相同（按 CellSeg1）：
- 冻结 SAM 的三个组件；
- 在图像编码器 qkv 的 q、v 两部分，以及掩码解码器 7 处注意力的 q_proj、v_proj 上各放一组 LoRA；
- 另有两类输出头。

零提示、IoU 预测头冻结、数据划分、指标、选模早停与 [FedAvg 全参数](SAM_FedAvg.md) 相同。

## 依据

- **PEGO 论文**：`archive/reference/SAM/thesis/LoRA/FedAvg + PEGO-SAM†.pdf`。
  - §3.3 Eq.(7)–(10)：每个投影带一组 N 个 LoRA，前向为 `W + Σ_i B_i A_i`；
  - 正则为 Preserve 加 Diversify，只加在每个 block 的 W_q、W_v 上；
  - 总目标为 `L_cls + α·L_OR`。
  - §4.2：Adam，lr=5e-4，r=4，α=1e-3，N 在 {2, 4, 6} 中搜索。
- **FedAvg 论文**：`archive/reference/SAM/thesis/LoRA/FedAvg.pdf`（McMahan et al.）。
- **PEGO 官方仓库**：[JudgingH/PEGO](https://github.com/JudgingH/PEGO)，commit `fb8700b4b92b0db168e1fb56b54d1631026c4f11`，
  本地位于 `archive/reference/SAM/code/LoRA/PEGO`。
  - `domainbed/networks/lora.py`（`LoRA_ViT_timm`、`_LoRA_qkv_timm`）：
    - 每个 block 的 qkv 上，q、v 各有 lora_nums 个 `nn.Linear(dim, r)` 和 `nn.Linear(r, dim)`；
    - A 用 `kaiming_uniform_(a=√5)` 初始化，B 置零；
    - 前向把各组增量直接加到 qkv 输出的前、后 dim 列，没有缩放，也没有 dropout。
  - `domainbed/algorithms/algorithms.py` 的 `PEGO.update`：先算正则循环 `loss_o`，再得到 `loss = loss_c + ld * loss_o`。
  - 优化器：`hparams_registry.py` 中 optimizer 为 adam、weight_decay 为 0；`optimizers.py` 直接用 `torch.optim.Adam`，betas、eps 取默认值。
  - `run.sh`：VLCS、OfficeHome、TerraIncognita、DomainNet 都用 `--ld 1e-3 --peft_hp 4 --lora_nums 4 --lr 5e-4`；PACS 用 `lora_nums 2`。
  - `trainer.py`：没有学习率调度，也不裁剪梯度。
- **FedAvg 参考代码**：shaoxiongji/federated-learning，commit `5a9da1a`，本地位于 `archive/reference/SAM/code/LoRA/federated-learning`。
  - `models/Update.py` 的 `LocalUpdate.train` 每次调用都新建优化器；
  - `models/Fed.py` 的 `FedAvg` 对 state_dict 的每个键分别平均（等权）。这里与其他 SAM 方法一样，按论文的 n_k/n 加权。

## 实际配置

| 参数 | 值 | 来源 |
|---|---|---|
| 每个投影的 LoRA 个数 N / 每个的秩 r | 4 / 4 | 用户指定；也是官方 run.sh 在 VLCS、OfficeHome、TerraIncognita、DomainNet 上的取值 |
| 前向 | `W x + Σ_g B_g A_g x`，各组直接相加，不除以组数，不乘 α/r，无 dropout | 官方 |
| 初始化 | 各 A 独立 `kaiming_uniform_(a=√5)`，B 全为 0；初始输出与原 SAM 相同 | 官方 |
| 位置 | 编码器 12 个 qkv 的 q、v；解码器 7 处注意力的 q_proj、v_proj；共 38 个投影 | CellSeg1 |
| 训练目标 | Dice + BCE + λ·Σ_投影 (Preserve + Diversify)，λ=1e-3 | 本 benchmark 的分割损失；正则与 λ 按官方 |
| 优化器 | Adam，lr=5e-4，betas=(0.9, 0.999)，eps=1e-8，weight_decay=0；A、B 与输出头同一学习率 | 官方 |
| 优化器状态 | 每个客户端每轮新建，不跨轮保留 | federated-learning；与其他 SAM 方法一致 |
| 学习率日程 / 梯度裁剪 | 无 / 无 | 官方 |
| 聚合 | 每层、每个投影、每组的 A 和 B 分别按可见客户端训练样本数加权平均后下发；输出头同样聚合 | 用户要求；FedAvg |
| 可训练参数 | 684,042（编码器 589,824，解码器 94,208，输出头 10），记为 0.7M(0.73%) | — |
| 精度 / batch / 轮数 | FP32（关 TF32）/ 4 / 最多 200 轮，每轮本地 1 epoch | 本 benchmark；官方为 FP16 前向、FP32 更新，集中式 5000 步，每个源域 32 张 |

`--lora_r` 表示每个 LoRA 的秩，`--pego_groups` 表示每个投影的 LoRA 个数，`--pego_lambda` 是正则系数（官方的 `--ld`）。
PEGO 不用 `--lora_alpha`、`--lora_dropout`、`--warmup_ratio`、`--max_grad_norm`，传了也会被忽略。

可训练参数量与 r=16 的 FedAvg + LoRA 相同：总秩都是 16，位置相同。但两者的优化器、学习率、缩放方式不同，
所以性能差异不能全部归因于正交正则。如果要单独看正则的作用，应固定本页配方，比较 `--pego_lambda 0` 和 `1e-3`。

## 正则项：按官方可执行代码

令 `D_g = B_g A_g`，`||·||_1` 为矩阵所有元素绝对值之和。对每个投影分别计算：

```text
Preserve  = Σ_g        || W D_g^T ||_1
Diversify = Σ_(g<h)    || D_g D_h^T ||_1
Loss      = Dice + BCE + 0.001 × Σ_(38 个投影) (Preserve + Diversify)
```

- **W 的取法**：编码器的 W_q、W_v 取融合 qkv 权重的前、后 dim 行，同官方的 `w[:in_features]` 和 `w[-in_features:]`。
- **成对范围**：Diversify 只在同一投影的组之间两两计算，每对计一次；不跨 q、v，也不跨层。
- **不归一化**：不按层数、投影数、组数或矩阵大小归一化。
- **转置方向按代码**：论文 Eq.(4)(6) 写的是 `W^T D_g` 和 `D_g^T D_h`，官方执行代码是 `W D_g^T` 和 `D_g D_h^T`，前者只留在注释里。两者一般不等价。这里按官方代码，与 CLIP、VLM 的 PEGO 一致。
- **解码器的矩形矩阵**：5 处交叉注意力的 q_proj、v_proj 是 256→128 的矩形矩阵，`W D_g^T` 为 128×128。官方只在 ViT 的方阵 q、v 上计算正则；把正则扩展到解码器的 14 个投影是本适配的一部分。

实现在 `network/SAM/sam_pego.py`。公式与 `network/common/pego.py`（CLIP、VLM 共用）相同，但计算改为按组批量：
- 前向 `Σ_g B_g A_g x` 写成一次拼接的乘法 `[B_1 … B_N]([A_1; …; A_N] x)`；
- 正则用矩阵结合律 `W D_g^T = (W A_g^T) B_g^T`、`D_g D_h^T = B_g (A_g A_h^T) B_h^T`，同一投影的 4 个组、6 个组对各用一次批量乘法算完，最后仍对完整矩阵求 L1；
- 每个投影的正则在反向时重算，不保留 out×out 的中间矩阵。

改成批量计算的原因是速度。SAM 每步有 38 个投影，逐组循环会产生几千个小 kernel：
- 第一版直接沿用 `network/common/pego.py` 的逐组循环，正式运行中每步约 1.58 s，比 FedAvg + LoRA 慢约 67%；
- 改成批量计算后，空闲 GPU 上每步 1.05–1.13 s，LoRA 为 0.91–0.92 s。

数学上两者相同；在真实尺寸上，新旧实现的 Preserve、Diversify 值一致，梯度只差 FP32 舍入（相对范数差 < 4e-4）。fold 1 最初用旧实现跑了约 2 轮，已删除，四折都用批量实现从头训练。

每组的 A、B 仍是单独的参数（`lora_A.g`、`lora_B.g`），初始化顺序与逐组实现相同。

**正则的量级**：GPU 冒烟测试（真实 SAM 权重，batch 4）记录到：
- 第一步 B=0，正则为 0，梯度也为 0（|x| 在 0 处的梯度取 0）；
- 一步 Adam 之后，Preserve 约为 1000，Diversify 约 0.8，λ×(Preserve+Diversify) 约 1.0；
- 同期 Dice+BCE 约 1.9。

（冒烟测试每轮只有两步，日志里记的是两步的均值，第一步为 0，所以记录值约为上述单步值的一半。）

可见正则从第二步起就是目标函数中不小的一部分。λ 沿用官方值，没有针对 SAM 调过；如需调整，只能用可见客户端的验证集。

## 联邦聚合

服务器和所有客户端从同一个模型副本开始，所以组编号一致。每轮每个可见客户端加载下发的全局参数，新建 Adam，本地训练 1 个 epoch 后上传全部 A、B 和输出头。
令 `p_i = n_i / Σ_visible n_j` 为可见客户端训练图像数的权重，对每层、每个投影（q 或 v）、每组 g：

```text
A_global[layer, proj, g] = Σ_i p_i A_i[layer, proj, g]
B_global[layer, proj, g] = Σ_i p_i B_i[layer, proj, g]
```

参数名里带组号（如 `image_encoder.blocks.3.attn.qkv.adapter_v.lora_B.2`），按名字逐个张量聚合，然后一并下发给所有可见客户端：
- 不跨组平均，也不重新匹配组；
- 不先合成 `B A` 再平均；
- 轮与轮之间不重新初始化。

没有私有参数，聚合广播后客户端模型就是全局模型，P=G；U 用同一个全局模型。

与 CLIP、VLM 的 PEGO 有一处不同：那两处每个客户端的 Adam 状态跨轮保留；SAM 的所有方法统一按 federated-learning 每轮新建优化器。

## 效率

- **Params**：每个客户端可训练 684,042 个参数，0.7M(0.73%)，与 FedAvg + LoRA 相同。
- **通信**：
  - 每轮每个可见客户端上传、下载全部 A、B 和输出头，各约 2.61 MiB；三个可见客户端每轮共 15.66 MiB。
  - 没有评估前的额外上传。
- **显存**：batch 4 时客户端训练峰值为 29.22 GiB，与 FedAvg + LoRA 相同（正则在反向时重算，不增加峰值）。
- **计算**：在空闲 GPU 上每步 1.05–1.13 s，FedAvg + LoRA 为 0.91–0.92 s，PEGO 约慢 15–23%。
  多出的时间主要来自 38 个投影的正则（每个投影 10 个不超过 768×768 的稠密矩阵，正向、重算、反向）。

## 输出与运行

结果写在 `result/SAM/fedpego_sam/`，文件与其他 SAM 方法相同。

`*_rounds.jsonl` 每轮另有 `components` 字段，记录各客户端本轮各项的步均值：
- `segmentation`（Dice+BCE）、`preserve`、`diversify`；
- `regularization` = λ×(preserve+diversify)。

`loss` 字段是总目标。验证、测试只算 Dice，不含正则。

```bash
SAM_PYTHON=/public/xingyuezhao/miniconda3/envs/fedfms/bin/python \
bash run_sam_benchmark.sh <GPU_IDS> fedpego_sam all
```

## 验证

`tests/test_sam_pego.py`：
- **前向与位置**：
  - 融合 qkv 和解码器单个投影的拼接前向，都与官方 `_LoRA_qkv_timm` 的逐组相加一致，k 部分不变；
  - LoRA 组位于编码器 q、v 和解码器 7 处注意力的 q_proj、v_proj，只有 A、B 和输出头可训练；
  - B=0 时每个注入的投影与原线性层逐位相同，整网输出与注入前一致。
- **参数量**：真实 ViT-B 结构下可训练 684,042 个参数，与 r=16 的 LoRA 相同。
- **正则**：
  - 在缩小版 SAM 上，Preserve、Diversify 的值与按官方 `PEGO.update` 逐组显式计算 `B_i A_i` 的循环一致；
  - 在小矩阵上梯度也一致，含解码器那种矩形投影；
  - 每个投影只有 1 个 LoRA 时 Diversify 为 0；
  - 模型里没有 PEGO 投影时报错。
- **方法**：
  - 优化器为 Adam(lr=5e-4, betas=(0.9, 0.999), eps=1e-8, wd=0)；
  - 一轮训练后，每个 A、B 张量都等于两个客户端结果按样本数 3:1 的加权平均，组之间不混合；
  - 冻结权重不变；通信为全部可训练参数；训练目标等于分割损失加 λ×(Preserve+Diversify)，各项分量的记录正确。
- **主循环**：
  - `components` 写进 `_rounds.jsonl`，第 1 轮之后正则为正；
  - 中断后续训与一次跑完的结果一致；
  - 最佳轮保存与早停分开（与 `tests/test_sam_main.py` 共用同一组断言）。
- **配置**：PEGO 的参数进入续训指纹；其他方法的指纹不受新参数影响，正在运行的 FedAvg、FedAvg + LoRA 实验仍能续训。

GPU 冒烟测试（`--smoke`，2 轮，真实 SAM 权重，batch 4）中训练、评估、存档都正常完成；它只验证流程，不代表正式结果。
