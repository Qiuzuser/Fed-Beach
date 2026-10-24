> 本文保留legacy实现与来源说明；当前双骨干v2配置、优化器和选模规则以[统一框架](VLM_UNIFIED_PROMPT.md)为准。

# FedPGP-LLaVA†：共享与私有输入 Prompt

新增入口 `fedpgp_vlm`。核查前，项目只有分类式CLIP版FedPGP，没有VLM版；本次实现面向LLaVA-Med生成式VQA的适配，†不能省略。原论文没有直接提出本实现的LLM表征定义或SLAKE/VQA-RAD结果。

## 冻结范围与图片冲突

用户文字明确要求冻结CLIP Vision Encoder、multimodal projector与Mistral-7B全部原始参数；图片却标注Projector全训练并聚合。本实现以**文字中的输入Prompt-only范围为准，Projector冻结且不聚合**。因此这是图片中共享Prompt/私有低秩分解设计的冻结Projector版本，不能宣称同时执行两种互斥配置。

只训练 `fedpgp_prompt.sigma`、`fedpgp_prompt.U`、`fedpgp_prompt.V`，对应：

```text
P_k = P_G + U_k @ V_k
P_G: (16, 4096)       # 代码名 sigma，共享
U_k: (16, 4)         # 客户端私有
V_k: (4, 4096)       # 客户端私有
```

没有LoRA、视觉Prompt、深层KV prefix或额外可训练分类器。CLIP、Projector、Mistral的embedding、attention/FFN、norm及lm_head全部冻结。

按图片给出的顺序，在LLaVA展开图像token、完成冻结Projector投影后，把连续Prompt插入图像特征之后、问题文本之前，原有BOS及指令特殊token保持原顺序：

```text
原始指令前缀 → Image Tokens → [P_1 ... P_16] → Question / Assistant → Answer
```

当前数据协议每条样本一幅图，要求一个image marker。插入位置由展开前后有效序列长度推导，变长batch右侧padding保持一致；Prompt与图像/指令/问题及padding的labels均为IGNORE_INDEX，只有回答tokens承担CE监督。训练、验证和生成使用相同插入逻辑。

## 官方依据与参数选择

- 论文：`/data/zlh/thesis/CLIP/FedPGP.pdf`，ICML2024 *Harmonizing Generalization and Personalization in Federated Prompt Learning*。
- 源码：`/data/zlh/code/CLIP/FedPGP`，commit `d43045b33f42beb192e8ac7b2da0222bf6cec3e6`。
- `trainers/fedpgp.py:PromptLearner`：sigma、U、V独立Normal(std=0.02)初始化，两私有因子均非零；通用Prompt分解为sigma+UV。
- `trainers/fedpgp.py:FedPGP.forward_backward`：任务CE + mu乘两列对比CE，正对为参考/全局，负对为全局/个性化。两可训练分支均保留梯度，参考冻结。
- `fed_utils.py:average_weights`：按参与客户端训练样本数加权。
- `federated_main.py`：默认n_ctx16、num_prompt1、bottleneck4、mu1、temp0.5、lr0.001、gamma1。
- `configs/trainers/PLOT/vit_b16.yaml`（发布脚本实际选择的配置目录）及Dassl defaults/optimizer：SGD、lr0.001、无warmup，single_step配合gamma1为常数lr，momentum0.9、weight_decay5e-4、dampening0、nesterovFalse。

| 本实现默认项 | 设置 |
|---|---|
| Prompt token数 / Prompt套数 | 16 / 1 |
| 私有分解rank | 4 |
| sigma、U、V初始化 | 独立Normal(mean=0,std=0.02) |
| 优化器 | SGD，lr=1e-3，momentum=0.9，wd=5e-4 |
| 调度 / warmup / 梯度裁剪 | 常数lr / 无 / 无 |
| 对比损失mu / temperature | 1 / 0.5 |
| 项目预算 | 最多200轮、每轮1本地epoch、batch16 |

这是一套**官方入口默认参数 + 发布脚本所用PLOT优化配置**，不是仓库所有实验唯一参数。仓库仅有的示例脚本 `scripts/plot_basetonew_base.sh` 另选了2套Prompt、rank8、mu0.5；本实现按图片的一套分解Prompt，使用官方入口的1套、rank4、mu1。另一个 `configs/trainers/PromptFL/vit_b16.yaml` 使用lr0.002、warmup/cosine，并非此处选择的配置。README提及的另一脚本在本地快照不存在。

原发布代码的配置合并发生在extend_cfg之后，不能假定命令行LR一定覆盖YAML；本页选择的PLOT与入口默认LR均为0.001。原本地2epoch、25轮、few-shot分类预算替换为项目既定200轮、1epoch、batch16及现有数据划分，不能声称训练预算原样复现。

## 对比目标如何适配到生成式VQA

原方法以CLIP编码的类别文本特征计算：

```text
L = CE_personal + mu * CE([cos(h_0,h_G), cos(h_G,h_k)] / temp, target=0)
```

本实现保留这个公式和梯度关系，但LLaVA没有原CLIP分类文本特征，因此明确采用下列迁移：

| 分支 | 输入 | 表征 |
|---|---|---|
| 参考h_0 | 冻结LLaVA，原图像/问题/指令，不插入Soft Prompt | 回答前最后一个输入token的最终hidden state，无梯度 |
| 全局h_G | 同一输入，图像后插入sigma | 同一语义边界的hidden state，梯度传给sigma |
| 个性化h_k | 同一输入，图像后插入sigma+UV | 同一语义边界的hidden state，梯度传给sigma/U/V |

任务CE使用个性化分支的回答预测。全局和参考分支只执行回答前的context，完全不传入gold answer；个性化分支虽用于teacher forcing，但在回答前取表征，因果attention阻止未来答案影响该表征。测试中更换全部真实答案后，对比损失逐位不变，任务CE发生变化。

原始代码参考是固定类别文本的CLIP特征；本实现参考是无Soft Prompt的冻结多模态LLM上下文特征。这是实质的VQA适配，不能将其写成原论文未改动的损失实现，也不应只保留sigma+UV而删除对比目标后仍称完整FedPGP。

每批含一次完整个性化前向和两次上下文前向。未另加载冻结教师模型，而是复用同一冻结基座；额外计算和带梯度的全局分支仍有成本，尚未测量完整7B训练耗时/显存或证明泛化收益。

## 联邦状态、G/P/U与精度

所有客户端从相同初始化开始。每轮只上传sigma，服务器按可见SLAKE客户端训练问答记录数 `n_i/sum_j(n_j)` 聚合，然后仅广播sigma。U/V及其优化器状态保留各客户端；广播不重新初始化或平均它们。参考分支不使用VQA-RAD或测试数据。

- G/U：使用服务器sigma，完全不读取任何客户端U/V，也不收集/平均私有因子。
- P：使用本轮广播后的sigma加该客户端自己的U/V。
- 服务器模型状态字典只包含sigma；恢复客户端状态必须包含完整sigma/U/V。

SGD momentum按客户端独立保存并跨轮延续。同GPU切换客户端时也加载首次训练的空状态，防止继承其他客户端动量；跨客户端动量不聚合。这明确修复官方串行复用单一local_trainer的状态混用，不宣称与该原型逐位等同。

基座非量化BF16，sigma/U/V及SGD momentum为FP32主状态，合成Prompt后可微转换为BF16进入LLM。余弦对比在FP32计算。冻结层eval，仅Mistral外层激活checkpoint调度开启；CLIP、Projector、内部Attention/Decoder的随机dropout关闭。生成时整体eval，第一步使用完整图像+Prompt+问题输入，后续使用KV cache，不重复插入Prompt。

normalized EM-ACC、SLAKE中英文、固定VQA-RAD作为U、O=(G+P+U)/3、仅验证X=(G_val+P_val)/2选模、严格新高保存最佳及独立min_delta早停等协议保留。

## 效率、记录和使用

Mistral hidden_size=4096时，共享65,536参数，私有16,448参数，总计81,984（0.081984M）。Params包含共享与私有参数。只传FP32 sigma：每客户端每轮上/下行分别256 KiB，共512 KiB；不计U/V评估上传，因为该协议不存在这一步。累计通信到实际停止轮，冻结基座初始化分发、验证/生成消息及checkpoint写盘不计入训练通信口径。Memory为客户端训练阶段peak allocated最大值。

checkpoint保存服务器sigma、每客户端sigma/U/V、独立SGD动量、RNG以及选模和效率状态。这里为同机联邦模拟，统一实验checkpoint包含所有客户端状态；“私有不上传”指算法通信协议，不意味着模拟器磁盘上没有这些参数。权重形状/键及配方指纹检查可拒绝其他方法或不同rank的checkpoint。

默认文件前缀 `fedpgp_vlm_n16_b4_seed0`：最佳 `.pth`、最新 `_last.pth`、逐轮 `_loss.csv` / 总loss图、`_metrics.csv`、`_result.txt`；新增 `_loss_components.csv` 记录每轮每客户端任务CE、对比损失、加权正则与总损失。验证teacher-forcing loss为CE，不混入训练对比正则。全部配方写入checkpoint、终端和结果文本。

```bash
# 当前原生统一配方；仅打印计划。完整用法见VLM_LAUNCHERS.md
bash run_llava_med_benchmark.sh 0 fedpgp_vlm all --plan_only
```

使用LLaVA-Med环境，或设置 `VLM_PYTHON`。模型、数据和seed沿用 `VLM_MODEL`、`VLM_DATA_ROOT`、`VLM_SEED`。本次没有启动正式7B训练。

## 验证

`tests/test_vlm_fedpgp.py` 覆盖分解/初始化、图像后插入及padding、直接执行官方正负对比计算片段的值与梯度对照、样本加权聚合、私有参数保留、通信和参数计数、全局分支不读私有NaN、异常后评估状态恢复、客户端SGD隔离及完整断点一致性。

`tests/test_vlm_fedpgp_integration.py` 使用真实LLaVA-Mistral+CLIP小模型在CPU FP32/BF16训练：sigma/U/V均有梯度且更新，所有原始参数（含Projector）无梯度且逐元素不变，激活checkpoint确实执行；任务CE与现有LLaVA前向一致，真实答案变化不影响对比表征。G/P两种Prompt的cache生成均与每步完整前缀重算对照一致，生成不修改私有因子。该验证不替代完整数据集训练。
