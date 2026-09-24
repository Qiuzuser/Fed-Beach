# C2A-LLaVA†：共享超网络生成 FFN Adapter

项目新增 `c2a_vlm`。冻结 CLIP Vision Encoder、Mistral 的全部原始参数（含 embedding、norm 和 lm_head）；在每层 Mistral FFN 输出后应用由一个共享超网络生成的 Bottleneck Adapter，完整训练 `mm_projector`。保留 Mistral 原有 block residual。按照参考图片采用 **w/o Label Embedding** 变体，论文中应写 `C2A-LLaVA† (w/o LE)`，说明这是从文本分类迁移到多模态生成问答的实现。

依据为 Kim et al., *Client-Customized Adaptation for Parameter-Efficient Federated Learning*, Findings of ACL 2023，论文 [ACL Anthology](https://aclanthology.org/2023.findings-acl.75/)，本地 `/data/zlh/thesis/VLM/C2A-LLaVA.pdf`。官方仓库 [yeachan-kr/c2a](https://github.com/yeachan-kr/c2a/tree/f6c88a6724bded35307108bb2c0868b30c22781f)，commit `f6c88a6724bded35307108bb2c0868b30c22781f`，本地 `/data/zlh/code/VLM/c2a`。同时核对了 `/data/zlh/reference/1.png` 至 `6.png` 的全部参考图。

## 模型和联邦更新

对于 FFN 输出 `h`，以行向量写法计算：

```text
I_l = input_tokens(context_l) + layer_tokens[l]
W = row_L2_normalize((hyper_lower @ hyper_higher).view(t, d*r) + adapter_bias)
D_l = (I_l @ W).view(1, d, r)
U_l = D_l.transpose(-1, -2)
Adapter_l(h) = h + GELU(h @ D_l + bias1) @ U_l + bias2
```

同一个超网络覆盖所有32层，通过可学习层编号 embedding 生成各层的不同权重。`D_l/U_l` 是可微计算结果，不是独立 `nn.Parameter`；梯度经过生成权重回到超网络及上下文计算路径。超网络只注册一次，避免参数量、优化器或 state_dict 重复计数。

可训练及通信的内容包括 `hyper_lower/hyper_higher`、`layer_tokens`、`input_tokens`、`adapter_bias`、`bias1/bias2` 和完整 Projector。所有这些参数按可见客户端训练问答数 `n_i / sum(n_j)` 分别聚合并广播。生成的 Adapter 权重不独立上传、平均或保存在 checkpoint 中。保留官方的样本加权 `FullFedAvgSolver.aggregate` 口径。

## 自回归 VQA 的上下文处理

参考图4的有效 token 池化落实为：每个 token 的 FFN 输出先 L2 归一化，再对每条样本的有效图像/问题前缀取均值，最后在当前 batch 内取均值，再经共享 `input_tokens` 投影，加层编号 embedding。池化不区分图像/文本分支，不引入医院ID、额外选择器或患者画像。

**用于超网络的上下文只能包含图像、系统提示和问题前缀。** 参考图4写出的 `[Image; Q; A]` 不能直接用于 teacher forcing 的全序列池化，否则未来的真实答案会通过 Adapter 权重影响更早的预测，形成标签泄漏。实现用首个受监督回答 token 的位置确定前缀，屏蔽全部答案、后续忽略位置及 padding。标准回答前缀仍按 Mistral 因果注意力进入语言模型；受限制的是用于生成整层 Adapter 的全局池化路径。

训练仅使用回答 token 的因果 CE：`logits[t-1]` 对齐 `labels[t]`。不建立答案词表类别分布，不使用真实答案构建 Label Embedding。论文 Table 3 的 w/o LE 提供了去掉标签嵌入的依据，但该消融的原始成绩不能视为当前 VQA 结果。

推理保留整批图像/问题的联合上下文，处理变长输入时先左填充并显式设置 position_ids。首次 prefill 为每层生成一次 Adapter，后续 KV-cache 解码复用这组权重；已完成生成的行仍属于最初的条件 batch，避免某一行提前 EOS 后改变其他样本的模型。生成结束或失败后清空缓存，加载其他客户端/服务器状态也清空缓存。没有跨请求累积统计或目标域校准。

本方法保留官方 batch 条件机制，预测可能随未标注 batch 的组成变化。G/P/U 使用固定的验证/测试顺序和 batch16；U 的当前输入 batch 会参与上下文计算，属于批内条件推理，不能将它描述为完全独立的逐样本推理，也不能将它与修改 batch/order 后的结果混为同一配置。

## 源码参数与论文差异

| 项目 | 当前配置 | 依据 |
|---|---|---|
| Adapter bottleneck `r` | 16 | 官方 `main.py --rank` |
| 条件 embedding 维度 `t` | 8 | `HyperAdapterNetworks.task_dim`；论文附录一致 |
| 因子维度 `s` | 32 | `main.py --con_dim` 实际默认；论文附录为64 |
| 因子初始化 | `Normal(0,0.01)` | 官方 `blocks.py` |
| 层 embedding / 上下文投影初始化 | PyTorch Embedding / Linear 默认 | 官方在加载预训练模型后新建 HyperTransformer |
| Adapter 和 hyper basis bias | 初始全零，参与训练 | 官方 `adapter_bias/bias1/bias2` |
| 激活 | GELU | 官方 `base_adapter_function` |
| 优化器 | PyTorch AdamW | `HyperFedAvgSolver.training_plm` |
| lr / betas / eps | `3e-4 / (0.9,0.999) / 1e-8` | 官方 lr CLI + AdamW 默认 |
| weight decay | 0.01，含 bias 和 embedding | 官方实际 AdamW 默认，不分 decay 组 |
| 优化器生命周期 | 每客户端每轮重建，轮内共用 | 每轮复制全局模型后调用 `training_plm` |
| scheduler / warmup / clipping | 均无 | 官方没有对应操作 |
| 本地 epoch / batch / 最大轮数 | `1 / 16 / 200` | 项目统一协议 |
| 客户端参与 | 所有可见客户端 | 项目协议；官方示例100客户端每轮抽25% |
| 精度 | 非量化 BF16 基座、Projector 和 Adapter 应用；FP32 超网络与 AdamW 更新 | 项目精度适配 |

官方 CLI 的 `--reg=1e-5` 没有传给 AdamW，实际 weight decay 是 PyTorch 默认0.01。本实现采用实际执行值。官方训练代码没有学习率调度，也不跨轮恢复 Adam 动量。

以下差异已写入每次运行的 recipe，不能声称同时逐项复制论文和发布代码：

- **权重共享方式**：论文明确 `D=Uᵀ`，源码却用同一扁平向量的 `view` 重排另一矩阵，并不等于转置。当前采用论文规定的转置共享；超网络因子乘积、basis bias、逐行 L2 归一化和共享 Adapter bias 保留源码实现。
- **池化**：论文式(4)为 batch max，源码使用 batch mean；当前采用源码的 batch mean。token 内部采用参考图的先归一化再 masked mean，源码则是先对所有序列位置 mean，再对结果归一化。当前明确排除 padding 和真实答案。
- **位置**：官方在 Attention 和 FFN 后都有生成 Adapter，本项目按统一策略只在每层 FFN 后插入；原有 Mistral Attention、FFN、norm、语言头均冻结。
- **任务与可训练输出模块**：官方训练分类头和完整 LE/CE 条件超网络；本项目为回答 CE、w/o LE，并完整训练 Projector。
- **运行模式与精度**：冻结 CLIP/Mistral 子层保持 eval，允许梯度通过它们流回可训练模块；Mistral checkpoint dispatcher 保持可用。超网络及归一化为 FP32，应用生成权重时转 BF16；Projector 的 Adam 更新临时转 FP32 后回写 BF16，没有额外保留 Projector 的长期 FP32 master 副本。官方代码的 autocast 只包围分类 loss，不能据此声称其骨干前向是 BF16。

## G / P / U、效率与保存

C2A 没有永久私有客户端参数。个性化体现为同一共享超网络根据不同上下文生成不同 Adapter。在本项目“聚合广播后评估 P”的定义下，G/P 对同一客户端、同一输入 batch 使用相同模型，所以 **G=P 是预期结果**。U 直接使用广播后的超网络和 Projector，根据当前未标注图像/问题 batch 推理；不参与训练、调参或 checkpoint 选择。

默认 Mistral-7B（d4096、32层、r16、t8、s32）的超网络共 **237,848** 个可训练参数。若 Projector 为含bias的 `1024→4096→4096`，它有20,979,712个参数，两者合计 **21.21756M**。生成的32层 Adapter 张量不是额外独立训练参数，缓存仍占用实际显存。运行时 Params/比例按真实模型计数；当前 VLM 的比例分母为模型驻留参数总数，包括新增超网络。

默认混合 dtype 下，单次单客户端上传或下载为 `237848×4 + 20979712×2 = 42,910,816 bytes`；一轮上传＋下载为85,821,632 bytes。日志按实际 dtype/shape 和实际停止轮次累计，排除基座初始分发、标量指标、传输封装及集中评估的模型搬运。Memory 记录训练阶段 PyTorch peak allocated，包含超网络计算、激活和优化器，排除生成阶段、reserved cache和进程外显存；未实测完整7B训练资源。

checkpoint 保存共享模型及各客户端副本、轮次、优化器审计快照、RNG、通信/显存统计和完整 recipe；没有私有 Adapter 或医院上下文状态需要额外恢复。开始下一轮仍按官方重建 AdamW。训练规则或维度改变会导致指纹检查拒绝旧 checkpoint。验证 X 严格最大值保存最佳模型，`min_delta` 仅控制早停；沿用每5轮验证、patience8、至少50轮及固定 VQA-RAD 泛化集。

统一启动：

```bash
bash run_vlm_benchmark.sh 0 c2a_vlm
```

直接入口 `python main_vlm.py --alg c2a_vlm` 采用相同默认参数。默认产物前缀 `c2a_vlm_r16_t8_s32_seed0`，输出到 `VLM_SAVE_DIR` / `--save_path`；包括最佳checkpoint、每10轮及正常结束/早停时的最新checkpoint、每轮loss CSV/曲线、能力/效率CSV、结果文本及 recipe。`--max_new_tokens` 用于 G/P/U 的实际生成上限。

验证包含官方超网络生成数值对照、转置共享与梯度、参数唯一性、前缀/答案/补齐隔离、样本加权聚合、通信字节、优化器重建、精确恢复，以及真实小型 CLIP+Mistral 的 FP32/BF16 梯度和生成测试。改变真实答案时，前缀 logits 和生成的 Adapter 保持不变；缓存生成与完整前缀重算一致，且激活检查点更新与未启用检查点一致。本轮未启动正式7B实验，也未复现论文的分类准确率。
