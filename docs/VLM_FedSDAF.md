# FedSDAF-LLaVA†

本项目此前没有 FedSDAF。新增入口 `fedsdaf_vlm` 是从 ViT 分类方法迁移至
LLaVA-Med 的联邦 VQA 版本，不能称为原论文已验证的 LLaVA 方法。
参考论文、发布代码和用户两张图片存在差异，下面列出实际执行的唯一默认协议。

## 核查来源

- 论文：`/data/zlh/thesis/VLM/FedSDAF-LLaVA.pdf`，FedSDAF: Leveraging Source
  Domain Awareness for Enhanced Federated Domain Generalization，所给版本
  arXiv:2505.02515v4。第 III-C 节、公式 1–6、Algorithm 1 和第 IV-B 节。
- 官方仓库：`https://github.com/pizzareapers/FedSDAF`，本地
  `/data/zlh/code/VLM/FedSDAF`，commit
  `d8c531abc7775d3a8f8491cefe126524ab7bf45a`。
- `network/modified_vit.py`：两个分支、GELU、1/4 bottleneck、残差系数和新增 LayerNorm。
- `train.py::epoch_site_train/GetFedModel`：交替 BKD、优化器及调度器。
- `network/FedOptimizer/Scaffold.py`：校正项、SGD 动量和控制变量公式。
- `utils/fed_merge.py` 及主训练循环：参数筛选、广播及发布实现的聚合问题。
- `/data/zlh/reference/1.png`、`2.png`：两张图片均已核对，要求冻结 CLIP/Mistral、
  完整训练 Projector、FFN 后共享 DI/私有 DA Adapter；DI 聚合，DA 不上传。

没有改动下载的官方仓库。

## 训练位置与前向

冻结 CLIP Vision Encoder 和 Mistral 的全部原始参数，包括 Attention、FFN、
embedding、原始 normalization 和 lm_head。每层原始 FFN 的输出 `h` 经过新增
bottleneck，然后保留 Mistral 原有的外侧残差连接。完整 `mm_projector` 参加训练与聚合。

| 部件 | 训练 | 传输 | 用途 |
|---|---|---|---|
| 每层域不变 DI Adapter | 是 | 是 | 全局分支 |
| 每层域感知 DA Adapter | 是 | 否 | 客户端私有分支 |
| 新增共享 LayerNorm | 是 | 是 | 全局分支残差输出归一化 |
| 新增双分支 LayerNorm 副本 | 是 | 否 | 本地阶段训练；广播后覆盖为共享 norm，按源码 |
| 完整 Projector | 是 | 是 | 每 batch 的共享更新阶段训练一次 |
| 轮初 DI 快照 | 否 | 否 | 本地双分支教师；从收到的 DI 复制 |

每个 Adapter 为带 bias 的 `Linear → GELU → Linear`，使用 `nn.Linear` 默认初始化。
默认宽度 `hidden_size // 4`，Mistral-7B 为 1024；没有为了减少成本改成 64 或 16。
新增 LayerNorm 的初始 weight=1、bias=0。各客户端从相同的随机 Adapter 初始化开始。

全局分支：

```text
LN_shared(h + DI(h))
```

本地 dual 分支：

```text
LN_local(h + 0.5 * DI_round_start(h) + 0.5 * DA_client(h))
```

本地阶段 `DI_round_start` 冻结，保留源码单模型与双模型之间的隔离。
不复制第二套 7B 骨干。一次 batch 按官方顺序执行四次前向、两次更新：

1. dual 分支无梯度前向，生成教师。
2. single/global 分支计算 `CE + KL(dual.detach || single)`，更新 DI、共享 norm、完整 Projector。
3. 用**更新后的 single** 重新前向，生成第二阶段教师。
4. dual 分支计算 `CE + KL(single_updated.detach || dual)`，只更新私有 DA 和双分支 norm。

两个 KL 都采用源码的 `F.kl_div(log_softmax(student), softmax(teacher))`，系数 1、温度 1，
不除以 2。分类损失迁移为因果回答 token CE：用位置 `t-1` 预测位置 `t` 的答案，
仅选择 labels != -100 且有效的回答位置。KL 对相同位置取平均，图像、问题、padding
不参与损失。每个样本必须有回答 token；冻结骨干保持 eval，梯度仍经过 LLM 回传到 Adapter。
切换分支前完成 backward，保证 activation checkpoint 重算使用同一分支。

Projector 是用户要求新增的共享训练部件，原 ViT 代码没有它。本实现只在共享阶段更新它，
第二阶段固定最新 Projector，只训练私有 Adapter；这一选择避免为私有分支再引入私有 Projector。

## 优化器与联邦更新

| 设置 | 实际默认值及依据 |
|---|---|
| 本地优化器 | SCAFFOLD 校正的动量 SGD，更新顺序与官方 Scaffold.step 一致 |
| 学习率 | 0.001 |
| momentum / dampening / nesterov | 0.9 / 0 / False |
| weight decay | 0.0005，包含 bias 和新增 LayerNorm |
| 状态生命周期 | 每客户端独立，跨轮保留动量和调度器 |
| 调度器 | StepLR(step_size=local_epochs × iters, gamma=0.1)，每个完整本地 epoch 后 step |
| warmup / 梯度裁剪 | 无；仍拒绝非有限 loss/gradient |
| batch / 本地 epoch / 最大轮数 | 16 / 1 / 200，按本项目统一 VLM 预算 |
| 评估 / patience / 最少训练轮数 | 5 / 8 / 50 |
| 精度 | 非量化 BF16；SGD 算术、动量与控制变量 FP32 |

源码 StepLR 的实际步长是 `local_epochs * comm`，因此这里前 200 个训练 epoch
均使用 0.001，最后一个 epoch 结束后才降到 0.0001。CLI 的 `step_size=0.2`
被源码用作 **GA 聚合权重调整幅度**，不是学习率每 0.2 epoch 衰减。

服务器按论文公式 6、Algorithm 1：

```text
w_k = 客户端 k 的训练 QA 数 / 所有可见客户端训练 QA 数
shared_next = sum_k w_k * shared_local_k
```

逐张量聚合 DI、共享 norm 与完整 Projector，FP32 累加后转换回模型精度并广播。
各客户端 DA 从不参与聚合。与源码一致，广播的共享 norm 同时覆盖 dual norm；其本地动量保留。

只为共享参数保留 SCAFFOLD 控制变量：

```text
本地梯度校正：gradient + c - c_k
c_k_next = c_k - c + (shared_round_start - shared_local) / (K * lr)
c_next = sum_k w_k * c_k_next
```

`K` 为该客户端本轮实际共享更新次数，即完整 loader 的 batch 数。
私有 DA 不具有服务器共同优化目标，因此采用相同动量 SGD、零控制校正；
不上传 DA 的参数、梯度或控制变量。控制张量均为 FP32，完整计入上下行。

## 论文与源码差异的选择

这不是逐行运行原始仓库；以下差异全部编码进 recipe 和 checkpoint 指纹。

| 差异 / 问题 | 本实现选择 |
|---|---|
| 论文公式 1 包含 MHSA；源码声明 MHSA 参数但 forward 没调用，图片也只有双 bottleneck | 采用源码实际前向，不添加无效 MHSA 参数 |
| 图片省略 LayerNorm；官方 forward 使用新增 adapter_norms | 保留新增 LayerNorm，不解冻 Mistral 原有 norm |
| 论文 KL 书写方向与 `kl_div` 源码相反 | 按用户指定的代码配方，用 teacher‖student；双向由两个阶段实现 |
| 源码在训练结束后 deepcopy 模型，再与自身相减，所谓上传梯度恒为零 | 按论文公式 6 真正平均客户端训练后的参数，不执行该无效服务器优化器步骤 |
| `UpdateLocalControl` 注释为 `1/(K*lr)`，实现遗漏 lr | 恢复注释给出的控制公式，使用真实轮初参数 |
| 源码为从不聚合的私有参数也汇总控制变量 | 只在共享空间使用控制校正，满足图片“不上传私有 DA” |
| 论文样本加权 FedAvg；源码额外 GA 动态权重且初始等权 | 默认选择论文 Eq.6，未声称复现源码 GA 扩展 |
| 原分类 fc_class 初始化后被冻结且不在优化器中 | LLaVA 使用冻结的预训练 lm_head，不引入随机分类器 |
| 源码根据未见目标域测试成绩挑选客户端、轮次和 checkpoint | 遵守项目协议：只用可见客户端验证选模，U 不参与选择 |
| ViT 分类、30 本地 epochs、不同数据集 batch | 迁移为 LLaVA 因果 VQA，沿用项目 1 epoch、batch16、200轮预算 |

论文描述、源码行为和此处修正不能混写成“完全一致复现”。论文建议命名
**FedSDAF-LLaVA†**，脚注写明：共享／私有 FFN Adapter 的 VQA 适配，采用论文样本加权聚合、
代码 BKD 与优化器默认值，修正共享控制更新并保持私有参数不传输。

## 评价、产物与开销

- G/U：只使用广播后的 DI、共享 norm、Projector；不读取任何客户端 DA 或轮初快照。
- P：广播后的 DI、共享 norm 和 Projector，加该客户端 DA，使用 0.5/0.5 dual 分支。
  P 的 norm 使用广播值，与源代码广播流程一致。与 FedDAT 的旧快照 P 分支不同。
- 选模仍使用可见客户端验证 X；VQA-RAD 为固定 U。VLM 使用项目 VQA 指标，不套用 CLIP BACC。
- checkpoint：服务器共享参数、每客户端共享/私有参数、独立 SGD 动量、StepLR、
  服务器及客户端共享控制、已完成轮数、RNG、效率状态和 recipe。
  临时 DI 快照在下一次本地训练开始重建；评估不用它，不需要在 checkpoint 冗余保存。
- 每轮记录共享/私有 CE、KL、各阶段 loss、总 loss、学习率，文件后缀
  `_loss_components.csv`。已有总 loss 曲线、G/P/U/O 和效率结果输出保持启用。

以 32 层、hidden4096、width1024、Projector 1024→4096→4096 为例：

| 参数 / 负载 | 数量 |
|---|---:|
| 共享 DI + norm + Projector | 289,841,152 参数 |
| 私有 DA + 本地 norm | 268,861,440 参数 |
| 可训练参数合计 | **558,702,592（558.7M）** |
| 额外冻结轮初 DI 快照 | 268,599,296 参数，不计入可训练参数 |
| 每客户端每轮单向传输 | 1,739,046,912 bytes：共享 BF16 权重 + FP32 控制 |
| 每客户端每轮上下行合计 | 3,478,093,824 bytes |

实际数值由加载模型的参数形状和 dtype 统计。当前 VLM Params 百分比分母沿用项目的
驻留模型参数统计，包含新增模块与冻结快照；上述表直接报告绝对数量。
通信是张量负载估计，排除冻结骨干初始化分发、指标标量、序列化和协议开销。
此默认宽度的成本较高，不能用小宽度 Adapter 的成本结论替代；完整 7B 显存、耗时和性能尚未测量。

## 使用与验证

```bash
bash run_vlm_benchmark.sh 0 fedsdaf_vlm
```

默认产物前缀 `fedsdaf_vlm_rf4_seed0`，目录由 `VLM_SAVE_DIR` 或 `--save_path` 指定。
直接 `python main_vlm.py --alg fedsdaf_vlm` 同样选择上述默认值。
显式 `--adapter_size` 是宽度消融，会改变参数量和 checkpoint 指纹。

验证包括官方 Scaffold.step 的逐步数值对照、KL 数值及梯度、四前向／两阶段更新顺序、
加权聚合和私有隔离、控制变量非零更新及通信计数、FP32/BF16 精确断点续训，
以及真实微型 CLIP + Mistral 的因果 mask、梯度、激活重算和缓存生成。
测试均在 CPU 进行，不代表已完成正式数据集或完整 7B 训练。

本次结果：新增 7 项单元测试、3 项真实模型集成测试通过；包含已有方法、
指标和启动协议的 108 项 CPU 回归测试与 20 项真实微型 VLM 集成测试均通过。
Shell 语法检查和 `git diff --check` 通过。未启动正式实验。
