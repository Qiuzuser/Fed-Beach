# FedMedCLIP：完整算法与复现口径

> 当前ISIC双骨干FP32版本见[统一Adapter框架](CLIP_UNIFIED_ADAPTER.md)：持久AdamW、公共图像/文本预处理，保留masked FAM、私有MLP/BN、等权聚合与通信编码。本文件保留旧入口的优化配方和原方法差异依据。

主方法 `fedmedclip` 实现完整 masked FAM + 私有 masked MLP，是当前唯一FedMedCLIP入口；旧兼容别名与FAM-only消融入口已归档。旧项目以普通分类 CE 训练、无可学习 FAM 掩码的简化版，不等于当前主方法。历史结果保持原样，不能更名后作为修正版结果。

## 来源

- 论文：`/data/zlh/thesis/CLIP/FedMedCLIP.pdf`。
- 官方仓库：<https://github.com/AIPMLab/FedMedCLIP>，核对 commit `cead82aa73c44a0c5d4a451203de7a41e2cae551`。
- 本地源码：`/data/zlh/code/CLIP/FedMedCLIP`。
- 配方：`Ours.py:116`；目标：`utils/training.py:784` 的 `attn_mlp` 分支；类别 KL：`utils/clip_util.py:400`。
- FAM：`nets/models.py:125`；私有 MLP：`nets/models.py:225`；掩码：`nets/models.py:452`。
- 通信格式：`utils/clip_util.py:339`；融合熵：`utils/testing.py:40`。

这是迁移到统一 BiomedCLIP benchmark、并声明修正发布代码问题的算法复现，不是与官方程序逐位相同的复制，也不声称已在当前数据集调参至最优。

## 模型与训练目标

完整 BiomedCLIP 双塔、投影和 logit scale 均冻结，骨干始终保持 eval。固定类别文本在 eval + no_grad 下计算，缓存后不保留文本塔的训练图。固定模板统一为 `This is a dermoscopic image of {class_name}.`。可训练模块为：

1. 共享 FAM：`MaskedLinear(D,D) → InstanceNorm → ReLU → MaskedLinear(D,D) → Softmax`；门控权重逐元素乘到视觉输出上，再 L2 归一化。InstanceNorm 显式使用 `(B,1,D)`，与官方逐图特征归一化等价。
2. 私有 MLP：三层 `MaskedLinear(D,D) → BatchNorm → ReLU`，接 `MaskedLinear(D,C_i)`。输出依客户端类别数及顺序确定；全部权重、偏置、阈值和 BN 状态保留在客户端。

每个 masked 层按输出行计算 `score = mean(abs(W), dim=1) - threshold`，前向掩码为 `score > 0.01`。权重和阈值都参与反向传播，偏置沿用发布代码、不乘掩码。

```text
L = L_contrastive + L_private_CE + 0.04 × L_class_KL
L_contrastive = [CE(S_batch, arange(B)) + CE(S_batch.T, arange(B))] / 2
L_class_KL = [CRKD(S_class, MLP_logits, T=2)
              + CRKD(MLP_logits, S_class, T=2)] / 2
```

`S_batch` 为每张图像与 batch 内每个样本的类别文本的相似度，乘冻结的 `exp(logit_scale)`；重复类别文本不去重，因此是 B×B 对角目标。`S_class` 为归一化图像与各类别文本的原始点积，不乘 100。CRKD 对每一类别沿 **batch 轴** softmax，再计算 KL 并平均类别；无额外 T² 系数，不 detach 任一方向。损失使用 FP32，模型前向使用 BF16 autocast。

沿用官方处理，训练 B=1 的 batch 跳过，避免私有 BN 报错。训练 loss 为实际更新 batch 的均值；整轮全为单样本时记 0、记录跳过数，不执行优化器更新。评估使用 eval，可以处理单样本。

## 默认优化配置

| 项目 | 当前默认值 |
|---|---|
| 优化器 | AdamW，每通信轮重建，轮内本地 epoch 共用 |
| FAM 学习率 | `5e-4 × 0.97^(round-1)`，round 从 1 开始 |
| 私有 MLP 学习率 | `1e-4 × 0.97^(round-1)` |
| betas / epsilon / weight decay | `(0.9,0.98)` / `1e-6` / `0.02` |
| 预处理 | 所有划分 Resize(224,224)、ToTensor、ImageNet mean/std；无随机增强，沿用官方 loader |
| benchmark 预算 | Batch 32、本地 1 epoch、最大 200 通信轮 |
| 精度 | 非量化模型，FP32 参数，BF16 autocast 训练 |

第 2 轮两组学习率为 `4.85e-4`、`9.7e-5`，AdamW 动量状态重新开始。学习率按轮号计算，无独立 scheduler 对象；配置记录 gamma、每轮实际学习率及优化器所属轮次。显式 CLI 覆盖进入配置和 checkpoint 指纹。

## 聚合、预测与效率

只聚合可见客户端 FAM，包括两层的权重、偏置、阈值；按发布代码对可见客户端等权平均。留出客户端不训练、不聚合。每客户端上传 FP16 + zlib 编码包，服务器解码成 FP32 后聚合，再按相同格式下发。服务器也加载实际下发包的解码值，使 G/U 和 P 的共享 FAM 一致。

- G/U：服务器 FAM + 冻结类别文本，不使用私有 MLP，不在留出域训练或适配。
- P：广播后 FAM 与本地 MLP 融合。FAM 概率为 `softmax(100 × S_class)`，MLP 概率为 `softmax(MLP_logits)`。逐图标准 Shannon 熵越低，分支权重越大；epsilon 为 `1e-8`。
- G/P/U 报告 BACC，O=(G+P+U)/3；验证 X=(G_val+P_val)/2 严格最大选模，测试 O 不选轮。验证间隔 5、patience 8、最低训练 50 轮。
- Params 计入 FAM 与私有 MLP 的全部可训练参数，包括阈值。D=512、8 类时，FAM 526,336，MLP 796,688，合计 1,323,024，即约 **1.323M / 0.675%**（完整双塔分母 195,902,721）。类别数不同时逐客户端统计，主表取可见客户端均值。
- Comm. 累计实际生成的各上下行压缩包长度，含字段元数据及 zlib 开销，计到实际停止轮，最佳轮另留快照。排除初始化骨干分发、集中评估分发、指标标量和网络协议开销；这是模拟编码载荷字节数，不是实测网络流量。BF16 非量化训练与 FP16 通信转换是不同环节。
- Memory 为客户端训练阶段 PyTorch 峰值已分配显存，包含私有 MLP；不把整个模拟进程的多客户端驻留量当成单客户端部署显存。

## 论文、代码与本项目的选择

| 分歧 | 采用的口径 |
|---|---|
| 论文 ISIC：MLP lr=1e-3、beta1=0.99；`Ours.py` 默认 1e-4、0.9 | 采用发布代码默认值，不声称为论文 ISIC 专用配置 |
| 论文 KL 动态双向权重；代码动态分支被注释 | 采用实际执行的双向等权平均 |
| 论文标准熵；代码对概率再次 log_softmax | 采用标准 Shannon 熵，声明与代码数值不同 |
| BinaryStep 仅在 abs(score)>1 传梯度，常规初始化附近阈值无法学习 | 修正为 abs(score)<=1 的有界直通估计；这是梯度修正，不宣称与官方梯度一致 |
| 论文公式 4 同时掩码偏置；代码不掩码偏置 | 保留未掩码偏置与 >0.01 前向门限 |
| 代码阈值 clip 未赋回；按上次前向临时 ratio 恢复，可在评估中改参数 | 仅训练时原地 clamp 到 [-5,5]；按当前参数判定活跃行不超过 1% 时清零阈值；评估不改变 checkpoint 参数 |
| 通信解码使用普通 Linear/ReLU6 模板，丢掉阈值 | 使用训练的 masked FAM 模板，严格检查字段完整性并聚合阈值 |
| 官方 CLIP ViT-B/32、默认 50 轮 | 迁移到 BiomedCLIP、200 轮上限及验证早停协议；主指标 BACC |

可学习阈值修正和标准熵会改变结果，论文应保留以上声明。通信格式与官方相同，也不能直接引用原论文通信数字；本项目按实际生成包计量。

## 运行与记录

使用现有四个 CLIP 入口，无新增启动脚本。例如用新目录运行 ISIC 全部留出折：

```sh
CLIP_SAVE_DIR=/data/zlh/code/Fed-Beach/CLIP_new/FedMedCLIP_v2/ISIC \
  bash tools/clip/run_isic_legacy_benchmark.sh 0 fedmedclip all
```

示例仅作说明，本次修复没有启动正式实验。其他数据集使用对应已有入口；四个CLIP脚本的`all`均包含完整的`fedmedclip`。

四个入口对此方法开启详细记录，每 10 轮保存最新 checkpoint，正常结束/早停补存；验证 X 严格新高立即保存最佳。记录 CLI、共享/私有模块参数、优化器两组参数、配方指纹、类别和数据划分、各损失分量、每轮学习率、G/P/U/O、最佳/实际轮数、通信、显存及 loss 图。

新 checkpoint 保存私有 MLP/BN、轮次、优化器、通信统计。旧简化版和旧 Full 版配方不兼容，恢复校验会拒绝接续；应使用新目录从头运行，不混合新旧实验记录。

## 本次验证

94 项相关回归测试通过，覆盖本方法、FedCLIP、指标、效率、记录、启动器、FedPGP、PromptFL、TRIP；随后针对损失分量绘图补测的 15 项也全部通过（与前述用例重叠，不应相加为独立用例数）。真实缓存 BiomedCLIP 在空闲 RTX A5000 上以 BF16、batch 32 完成前向、反向、AdamW 更新和含单样本的评估；六组阈值均有非零梯度并更新，冻结视觉骨干没有梯度，重复文本编码一致。独立提取官方函数，验证 FAM 前向、完整损失及相似度/MLP 输出梯度一致；通信包与官方 `compress_model` 逐字节一致，修正模板解码保留全部阈值。测试未运行完整数据集训练，不能据此声称已复现论文性能。
