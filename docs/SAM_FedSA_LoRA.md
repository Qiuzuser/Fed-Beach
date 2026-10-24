# SAM FedSA-LoRA-SAM† 核对

当前Nuclei双骨干实验以[SAM统一LoRA框架](SAM_UNIFIED_LORA.md)为准：单通道H，
38处Q/V、684,037个训练参数，dropout=0，持久客户端Adam；P_val选轮。
G/U临时等权平均B，并按可见validation选择一个未平均的私有H。
新版评估通信包含B/H上传、平均B及其余候选H下载；私有模型不被覆盖。
下文的SGD、两通道头、平均H和集中评估通信为legacy历史配置，不用于当前正式实验。

本方法是 FedSA-LoRA（Guo et al., *Selective Aggregation for Low-Rank Adaptation in Federated Learning*, ICLR 2025）
迁移到零提示 SAM 的版本（`--alg fedsalora_sam`）。† 表示这是对原方法的适配，不是原样复现。

LoRA 的插入位置与 [FedAvg + LoRA](SAM_FedAvg_LoRA.md) 相同（按 CellSeg1）：

- 冻结 SAM 的三个组件；
- 在图像编码器 qkv 的 q、v 两部分和掩码解码器 7 处注意力的 q_proj、v_proj 上加 LoRA，r=16；
- 另有两类输出头。

两者的区别只在聚合方式和优化配方。零提示、IoU 预测头冻结、数据划分、指标、选模早停与
[FedAvg 全参数](SAM_FedAvg.md) 相同。

## 依据

- 论文：`archive/reference/SAM/thesis/LoRA/FedSA-LoRA-SAM†.pdf`。A 与 B 都训练，只有 A 上传聚合；B 留在本地，承载客户端特有的知识。
- 官方仓库 [Pengxin-Guo/FedSA-LoRA](https://github.com/Pengxin-Guo/FedSA-LoRA/tree/5e616a06e806a8804e09820ddebfcbd2363f0a2f)，
  基于 FederatedScope。SAM 的图像编码器是编码器结构，所以对应 RoBERTa-large 的 GLUE 分类配置
  `federatedscope/glue/yamls/fedsa-lora.yaml`：
  - `personalization.local_param: ['lora_B', 'classifier']`。`core/trainers/utils.py` 的 `filter_by_specified_keywords`
    按子串匹配，名字含 `lora_B` 或 `classifier` 的参数不上传；
  - peft LoRA：`r: 8, lora_alpha: 16, lora_dropout: 0.05`，缩放为 α/r；
  - `train.optimizer.lr: 2e-2`，其余取 FederatedScope 默认值：SGD，momentum=0、weight_decay=0，
    无学习率调度（`scheduler.type: ''`），不裁剪梯度（`grad.grad_clip: -1`）；
    优化器在每轮训练开始时新建（`torch_trainer._hook_on_fit_start_init`）；
  - `core/aggregators/clients_avg_aggregator.py`：按本地训练样本数 / 总样本数加权平均。

## 实际配置

| 参数 | 值 | 来源 |
|---|---|---|
| r | 16 | 用户指定；官方为 8 |
| α | 16，缩放 α/r = 1 | 官方取 16；LoRA 论文把 α 视为与 r 无关的常数，r 改为 16 时不变 |
| LoRA dropout | 0.05，q、v 分别采样 | 官方；peft 中 q、v 是两个独立模块，编码器融合 qkv 里的 q、v 也分别采样 |
| 位置 | 编码器 12 个 qkv 的 q、v；解码器 7 处注意力的 q_proj、v_proj | CellSeg1 |
| 上传聚合 | 所有 LoRA A，按可见客户端训练样本数加权平均后广播 | 官方 |
| 留在本地 | 所有 LoRA B，以及两类输出头（对应官方的 `classifier`） | 官方 |
| 可训练参数 | 684,042（A 352,256，B 331,776，输出头 10），Params 记为 0.7M(0.73%) | — |
| 优化器 | SGD，lr=0.02，momentum=0，weight_decay=0，每轮新建 | 官方与 FederatedScope 默认 |
| 学习率日程 / 梯度裁剪 | 无 / 无 | FederatedScope 默认 |
| 精度 / batch / 轮数 | FP32（关 TF32）/ 4 / 最多 200 轮，每轮本地 1 epoch | 本 benchmark；官方为半精度、每轮 10 个 batch（每个 128 条） |
| 损失 | Dice + BCE | 本 benchmark |

## G、P、U 的模型（本 benchmark 对原方法的改造）

原论文只评估各客户端自己的模型，没有全局模型；服务器上也只有 A，没有 B。这里自己构造一个全局模型：

- **P**：各可见客户端用自己的模型，即广播的 A 加本地的 B 和输出头，在自己的测试集上评估。
- **G、U**：用构造的全局模型，即聚合后的 A，加各可见客户端 B 的直接平均（算术平均，不按样本数加权）。
  - 输出头同样只在客户端上，按同样的规则直接平均。
  - 与 CLIP/VLM 的 FedSA-LoRA 一致。A 的聚合仍按官方实现的样本数加权，两者不要混淆。
- **评估前的上传**：每次评估前，各可见客户端上传一次 B 和输出头，供服务器构造全局模型；这部分计入通信量。
  服务器不把平均后的 B 下发覆盖客户端，所以客户端的 B 一直是私有的；但评估时 B 会上传，不能说"B 从不离开客户端"。
- **留出客户端**不参与训练，没有私有 B，只用全局模型评估 U。
- **初始化**：各客户端从同一份初始私有参数开始，B 全为 0，输出头是同一个随机初始化。

## 效率

- **Params**：每个客户端可训练 684,042 个参数，0.7M(0.73%)。
- **训练通信**：每轮每个可见客户端上传、下载 A，各 352,256 个 FP32 参数（约 1.34 MiB），三个可见客户端每轮约 8.06 MiB。
- **评估通信**：每次评估前每个可见客户端上传 B 和输出头 331,786 个 FP32 参数（约 1.27 MiB），三个客户端约 3.80 MiB。
  这部分计入 Comm.，结果文件另记在 `evaluation_upload_bytes`。
- **显存**：与 FedAvg + LoRA 同一量级；SGD 没有动量状态，略少一些。

## 输出与运行

结果写在 `result/SAM/fedsalora_sam/`。checkpoint 中保存全局 A 和每个可见客户端的私有 B、输出头，续训时一并恢复。

```bash
SAM_PYTHON=/public/xingyuezhao/miniconda3/envs/fedfms/bin/python \
bash run_sam_benchmark.sh <GPU_IDS> fedsalora_sam all
```

## 验证

`tests/test_sam_fedsalora.py`：
- 参数划分：A 共享，B 与输出头私有，两者覆盖全部可训练参数且不重叠；优化器为无动量 SGD；
- 一轮训练后，A 等于各客户端训练结果按样本数的加权平均，B 与输出头保持各自的训练结果且彼此不同；
- P 模型等于全局 A 加本客户端私有参数；G 模型的私有部分是各客户端的算术平均（两客户端样本数 3:1 时，
  A 按 3:1 加权、B 与输出头按 1:1 平均）；
- 训练通信只含 A，评估通信为各客户端的 B 与输出头；checkpoint 往返；
- 编码器 q、v 的 dropout 在 `independent_dropout=True` 时分别采样，评估时不加 dropout；
- 主循环中 P 与 G 不同，总通信量等于训练通信加评估上传，中断后续训与一次跑完的结果一致；
- 旧 checkpoint 中没有评估传输计数时按 0 恢复。
