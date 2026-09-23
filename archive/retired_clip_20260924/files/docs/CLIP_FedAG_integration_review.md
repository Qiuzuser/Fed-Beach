# FedAG 接入前核对：范围、输入与官方差异

状态：已核对论文和本地发布代码；尚未接入训练入口、替换主表方法或启动实验。需要先明确客户端模型口径与合成数据来源，避免将实质改造误称为严格复现。

## 来源

- 论文：`/data/zlh/thesis/CLIP/FedAG.pdf`，*Enhancing Foundation Models with Federated Domain Knowledge Infusion*，§3.1–3.4、附录 C、Algorithm 1。
- 官方代码：<https://github.com/JackqqWang/fedag>。
- 本地目录：`/data/zlh/code/CLIP/fedag`，commit `e81ab32778b37c57df6a53093a0917cdc6f0670b`。

## 核心流程与当前 benchmark 的关系

| 项目 | 官方 FedAG | 当前协议中的接入问题 |
|---|---|---|
| 客户端 | 全参数训练独立 `vit_tiny_patch16_224` 分类器，见 `Client.py:11`、`:63` | 不只是冻结 BiomedCLIP 后的私有 MLP；增加了可训练骨干及预训练来源 |
| 服务器 | 冻结 CLIP，各可见域一个视觉特征门控 Adapter，加共享融合层 | 服务器部分符合视觉输出 Adapter 范围，但不足以构成完整 FedAG |
| 数据 | 各可见域/类别的 Stable Diffusion 2.0 合成图像，见论文 §3.1 和 `models/CLIP_adapter.py:132` | 这是训练必要输入；不得拿 validation、test、留出域数据代替，也不能直接集中真实客户端私有训练图像而仍声称原方法 |
| 联邦交互 | 上传客户端分类器及合成数据质量分数，服务器双向蒸馏后返还各客户端分类器 | 不是 FedAvg 聚合 Adapter；只保留 Adapter 加权平均会删掉核心方法 |
| 域间融合 | 各域 logits 经 `Linear(C,1) → ReLU`，跨域 softmax 加权 | 官方要求相同类别集合/顺序，见论文 §3.3.1；COVIDXR 的异构标签空间必须另做显式适配 |
| G/P/U | 全局是多 Adapter 融合 CLIP；客户端是独立轻量 ViT | 若保留原法，P 将来自另一类模型，不能笼统描述为广播同一 CLIP 后的本地能力 |

不改变原法的接入方案：服务器使用统一冻结 BiomedCLIP，保留官方客户端 ViT-Tiny、合成数据和双向蒸馏，列为允许这些额外资源的扩展基线，单独披露服务器/客户端开销。

维持所有客户端冻结 BiomedCLIP 的方案：将客户端替换为 BiomedCLIP 输出端分类模块，保留质量打分、双向蒸馏和域间融合。这是 **FedAG 适配版**，必须声明客户端骨干及优化空间改变；仍然需要合成数据。

## 发布代码实际配置

| 参数/阶段 | 发布代码 | 论文附录 C |
|---|---|---|
| 客户端本地训练 | Adam lr=3e-4，每轮开始重建 | Adam lr=1e-4 |
| Adapter 初始化 | Adam lr=1e-4，20 epoch | 5 epoch |
| 服务器交互 | Adam lr=1e-4，2 epoch；每组域 batch 重新创建优化器 | 互学习 3 epoch |
| betas / eps / weight decay | Adam 默认 `(0.9,0.999)` / `1e-8` / `0` | 未在所读附录明确给出 |
| KD | 调用显式 alpha=0.5，函数默认温度 1，KL×T² + CE | 按正文互学习目标 |
| 域间正则 | lambda=0.1；执行分支无 margin | lambda=0.1，delta=1e-3 |
| 客户端动量混合 | 执行流程没有实现 | 公式 1，gamma=0.9 |
| 轮数/本地 epoch/batch | 10 / 10 / 32 | 10 / 10 / 32 |
| 合成数据规模 | 每域随机选 1000 条（非每类 1000），`server_syn_ver=2.0` | 需结合原合成数据设置 |

出处：`options_fedag.py:27` 起，`Client.py:60`，`FedAG_main.py:217`、`:303`，`utils_ag.py:191`。若采用当前 benchmark 的 200 轮上限、本地 1 epoch，必须保留该训练预算适配声明；服务器初始化及互学习不是客户端 local epoch，计算和通信要分别计入。

## 已确认的代码限制

1. `models/CLIP_adapter.py:10` 导入 `utils_FedAdapter`，该文件不在指定仓库及相邻 `/data/zlh/code/CLIP` 中。实际同名数据函数存在于 `utils_ag.py`，可在实现时迁移修正，不能将原仓库视为开箱可运行。
2. `FedAG_main.py` 反向蒸馏按 `clients[i]` 对应域 i，仅在一域一客户端时成立。本项目每个可见客户端视为独立域，可采用该特例，仍应通过显式映射实现。
3. `models/CLIP_adapter.py:365` 附近按第 i 个 Adapter 的类别列表构建 logits；共享融合层及 `torch.stack` 要求同一类别数和语义顺序。ISIC 等统一类别任务可直接满足，COVIDXR 不可静默套用。
4. 论文要求客户端动量混合，发布代码缺失；此外正文/附录和代码的多个 epoch、学习率不同，无法笼统承诺同时完全一致。应先选定并记录代码默认配方或论文补全配方。
5. 仅检查了 `/data/zlh/datasets` 和 `/data/zlh/databases` 三层以内含 synthetic/fake/diffusion/fedag 名称的目录，未发现匹配项；这不足以证明其他位置没有合成数据，仍需实际路径/清单。

待确认：采用哪一种客户端模型口径；各数据集合成图像路径及域/类别映射。确认后才能确定模型、checkpoint、G/P/U 以及 Params/Comm/Memory 的完整实现，不能先登记一个缺少蒸馏输入的可运行 FedAG 方法。
