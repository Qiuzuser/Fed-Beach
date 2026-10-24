# VLM 全参数与 LoRA 统一实验框架

协议版本：`vlm_mistral_dual_fp32_master_v2`。新入口为 `main_vlm.py`，
共用 `network/VLM/unified.py`、`network/VLM/unified_lora.py` 与 `alg/VLM/unified.py`。
两种骨干分别训练，分别报告四折均值。三种LoRA共用本框架；全参数基线保留独立方法组。
Prompt使用[Prompt v2](VLM_UNIFIED_PROMPT.md)，Adapter与FedSPU使用各自原生框架。

## 方法与参数范围

| 方法 | CLI | 训练范围 | 聚合与广播 | P / G、U |
|---|---|---|---|---|
| 全参数 FedAvg | `fedavg_vlm` | CLIP 视觉塔、原始 Projector、Mistral 全部参数 | 全部可训练参数，按训练 QA 数加权 | 聚合后模型，P=G |
| FedAvg + LoRA | `fedavglora_vlm` | Mistral A/B + 完整 Projector | A/B、Projector，按训练 QA 数加权 | P=G |
| FedSA-LoRA | `fedsalora_vlm` | 同上 | A、Projector 按训练 QA 数加权；B 私有 | P：广播后的 A + 本地 B；G/U：共享 A + 可见客户端 B 的临时等权平均 |
| FedAvg + PEGO | `fedpego_vlm` | 4 组 A/B + 完整 Projector | 同组编号的 A/B、Projector，按训练 QA 数加权 | P=G |

Mistral 的 32 层均注入 `q/k/v/o_proj` 和 `gate/up/down_proj`，共 224 处。
GQA 按实际投影尺寸构造，Q/O 为 4096，K/V 为 1024。Projector 为原始
1024→4096→4096、GELU，两层 weight/bias 均训练，初始化不变。

普通 LoRA / FedSA 的 r=α=16，PEGO 为 4×rank4，每组 scale=1，直接求和。
无 dropout，无新 bias。独立 CPU generator 产生同一个 rank16 Kaiming A，
PEGO 按行拆分；所有 B 初始化为零。普通与个性化方法初始化完全一致。
预期 LoRA A/B 合计 41,943,040 个参数，Projector 20,979,712 个，合计
62,922,752 个；百分比以实际完整骨干参数量为分母。启动时写入 `model_structure.json` 核验。

PEFT 冻结 CLIP、所有原始 Mistral 参数及 NeXT `image_newline`，包括 embedding、
RMSNorm、lm_head；不增词表或分类头。全参数基线也更新 NeXT `image_newline`。
CLIP 使用倒数第二层特征，所以全参数模式中末层等不在损失通路上的参数可能没有梯度；
保留官方特征选择，不改成末层来制造梯度。

## 数值与优化

- 非量化；BF16 autocast 前向计算，反向沿相同计算图。TF32 关闭。
- 所有可训练参数持久保存为 FP32，梯度与累积为 FP32，Adam 一、二阶矩 FP32；
  CE、归一化累积、梯度范数与 PEGO 归约使用 FP32。冻结参数可用 BF16 存储。
- 先以 FP32 加载源权重，再转换冻结参数；避免 Projector 或全参数主副本先经过 BF16 舍入。
- AdamW β=(0.9,0.999)，eps=1e-8，weight_decay=0；每客户端独立跨轮保留 moments/step。
- LoRA LR=1e-4，Projector LR=2e-5；全部因子和组使用相同 LR。
- 全参数优化器未在需求中另给数值，框架预设所有原始参数 LR=2e-5，其他配置同上；
  这是项目基线预设，不声称复现 CoVFT 的额外目标。
- 3% warmup + cosine 按客户端累计优化步推进，跨轮不重启；裁剪全体可训练参数范数为 1。
  warmup 的第一个优化步 LR=0，沿用常规线性 warmup 定义。
- 每轮每客户端一个完整 epoch；micro-batch=2，累积64，正常有效 batch=128。
  尾批、尾累积窗口均保留。每个 micro-batch 对有效回答 token 的 CE 求和，
  每次更新前将累积梯度除以该窗口真实 token 总数，不对 micro-batch 均值再平均。
- PEGO 保留原实现的 Preserve + Diversify L1 总和，默认系数 `1e-3`（需求未另定），
  每次优化更新加一次；按行分块精确计算，不近似，也不按组数平均。

训练器串行复用一份 GPU 模型模拟客户端，客户端状态保存在 CPU。
Full FT 默认将 FP32 Adam 参数副本和状态置于 CPU，GPU 模型参数及梯度仍为 FP32；
LoRA 默认优化器在模型设备计算，轮间状态转存 CPU。
因此 Full FT 仍需较大 GPU 显存、数百 GB 级主存和大型完整检查点空间；
不能用 LoRA 的实测显存推断 Full FT 的可部署性。当前入口不做多卡 DDP/FSDP。

## 原生处理、损失和解码

| 骨干 | 固定模型 revision | 固定代码 revision |
|---|---|---|
| LLaVA-Med v1.5 Mistral-7B | `91bb16c122001ddc9cf1fd36ce1dae09448943a2` | `30697ca50b5c29a8e955c99330b259776aef27b9` |
| LLaVA v1.6 Mistral-7B / NeXT | `f13b6254afb9d96a82e6f568d7a01101923b3ed9` | `c121f0432da27facab705978f83c4ada465e46fd` |

CLIP 配置/处理器版本固定为 `ce19dc912ca5cd21c8a653c79e251e808ccabcd1`。
原始两个多模态 checkpoint 含自身视觉塔参数；加载器在读取模型权重前建立视觉子模块，
确保这些参数被加载，不被重新下载的基础 CLIP 权重覆盖。
所有模型、tokenizer、处理器文件按 SHA256 核验并记录，代码必须处于固定提交且无修改。
依赖固定在 `requirements-vlm-unified.txt`；两个原生 `llava` 包分别在独立进程导入。

Med 居中补方形后走官方处理器得到336×336、576个 patch token。
医学版原生 `expand2square` 含随机1像素偏移；本协议根据“无随机增强”要求固定居中，
其他处理步骤不变。NeXT 原样保留官方 AnyRes 网格和 spatial_unpad，逐题保存实际视觉 token 数。
RGB 图像只经处理器执行一次 /255 和 CLIP 标准化。

使用各自官方 `mistral_instruct`，保留 `<image>` 与回答边界。问题统一追加：

```text
Answer the question using a single word or phrase.
```

中文追加“请用一个词或简短短语回答问题。”，训练和推理完全一致。
只监督回答及 EOS，问题/指令/视觉/padding 标签为 −100。原生模板的回答边界由 token 前缀一致性检查保护；
模板在回答两侧产生的独立空白 token 保留为输入但标签为 −100，不进入有效回答 token 计数。
序列上限4096按展开后的视觉+文本计数；推理预留64个新 token。
超长策略是带样本 ID、实际长度、视觉长度明确报错，不丢弃样本、不截断视觉序列。

`eval()` 下逐条 QA greedy 解码：不采样、单 beam、单答案，最多64个**新** token，
EOS 提前结束；不应用 temperature/top-p/top-k 或重复 n-gram 限制。
实现逐 token argmax，已经与原生 Transformers greedy 输出 token IDs 对照。
保存完整原始 decode（不 strip/清理空格）、含特殊 token 的 decode、生成 IDs、长度和停止原因。

## 数据、选模与检查点

只用 `dataset/VLM/splits/70_10_20_seed0_no_binary_conflicts_nonempty_v3` 中四源固定清单。
已剔除空答案QA `SLAKE-EN:train:001622`，共57,172条；其余样本的划分与顺序不变。
四个客户端顺序：SLAKE-EN、VQA-RAD、VQA-Med-2019、PathVQA。每折三个可见、一个未见。
沿用已有按图像分组的7:1:2及逐折源端排重；U 使用留出库全部保留 QA。
聚合权重使用排重后各可见客户端真实训练 QA 数，不用图像数。

v2按最新统一要求采用`selection_policy=objective`：FedAvg全参数、FedAvg-LoRA和PEGO使用G_val，
FedSA使用P_val。G/P平均只作诊断，不选模或控制早停；test/U/O不参与选型。
旧v1的平均选模检查点保留在原目录，不恢复为v2，不与v2合并四折成绩。

最多200轮，默认正式预算200轮；每轮聚合、广播后验证。
任意未舍入严格新高保存最佳完整状态，同分保留较早轮；
`stop_ref` 只有严格超过旧值+0.001才更新并清零计数。
最少50轮，40次验证不改善早停。每10轮及正常结束/早停保存 `last.pth`。
`best.pth` 和 `last.pth` 均包含共享/私有 FP32 参数、各客户端 Adam 状态、累计步数、
选择器、RNG、成本、数据/模型/代码身份；恢复选择其中轮次最新的完整状态。
中途失败回退到最近完整检查点；未完成客户端/轮次不能保存或聚合。
恢复在改写模型前核验共享/私有FP32参数、全部LoRA优化器矩、Adam step、累计调度LR、训练/通信计数；
缺失私有B或缺失客户端优化器状态均拒绝恢复，不会静默重建moments。

Normalized EM 沿用项目的 `normalized_em_numeric_preserving_v1`，保留符号、小数、百分号、
单位等医学数值信息；不新增同义词或模糊匹配。
G/P 为可见客户端宏平均，U 在留出库整体计算；同一最佳 checkpoint 报 All/Open/Closed 及样本数。
某客户端缺某题型时该题型返回 null，宏平均只含有该题型的客户端，并记录客户端数。
O 对三个能力的对应指标取均值。每题原始记录包含 ID、图像、客户端、题型、语言、
方法/骨干/种子/折/轮/checkpoint、问题、完整提示、参考答案、归一化前后输出、EM及生成信息。

默认队列对每个“方法×骨干×折”运行 LR 的0.3×、1×、3×，两组 LR 同倍缩放。
三个候选只运行训练和 validation；先按最佳 X_val 选择候选，同分保留较早列出的候选，
之后才评估所选候选的 test/U。搜索成本单独汇总，不能将其它候选成本隐去。

效率报告：Params 对完整骨干参数量取百分比；Rounds 同时报 argmax X_val 和实际停止轮；
Comm 为 FP32 参数逻辑载荷，分别记录训练上传/广播、FedSA 验证/最终评估所需 B 上传及
平均 B 向可见客户端广播。初始化部署、文件系统检查点 I/O 不算通信，且没有宣称这些字节为实测网卡流量。
Memory 报 PyTorch 峰值 allocated 和 reserved，涵盖训练与评估，非整卡其他进程占用。
四折报告 G/P/U/O 均值、最佳/停止轮均值及逐折值；通信另给到最佳均值、实际总量、全部搜索总量。

## 运行

统一使用两个[固定骨干shell入口](VLM_LAUNCHERS.md)，方法选择为`full_lora`。
每个骨干默认四折、三档学习率，共48次候选训练；两个模型分别运行并报告。

```bash
# 准备统一Python环境及完整模型资产
bash tools/vlm/setup_vlm_unified_env.sh
.venv-vlm-unified/bin/python tools/vlm/prepare_vlm_unified_assets.py

# 预览，不训练；可从任意工作目录使用脚本的绝对路径
bash run_llava_med_benchmark.sh 0 full_lora all --plan_only
bash run_llava_next_benchmark.sh 1 full_lora all --plan_only

# 正式执行；完整权重及数据准备就绪后使用。重复命令恢复兼容checkpoint。
bash run_llava_med_benchmark.sh 0 full_lora all
bash run_llava_next_benchmark.sh 1 full_lora all

# 只运行一个留出折；显式单LR诊断
bash run_llava_med_benchmark.sh 0 full_lora 0 --single_lr --plan_only
```

`all`作为方法选择时运行全参数与四范式共13方法，每骨干52折实验/156次候选训练。
可以用具体方法名替代范式名；`--seed`、`--assets`、`--data_root`、`--split_dir`、`--output_root`控制公共配置。
默认结果仍为`result/VLM/<范式协议版本>/<骨干>/<方法>/unseen<折>_seed<种子>/`，
各范式目录保留`summary.json/csv/md`；候选LR由可见validation选择，所选状态才运行test/U。
旧分散shell和Python队列已经删除，训练后端保留；源码指纹不一致的旧checkpoint不能强行恢复。
模型资产需完整，小模型功能验证不是完整7B医学问答实验。

## 验证边界

测试包括真实张量的224处注入、GQA/初值对齐、PEGO值与梯度、按token累积、
样本加权聚合、私有B、FP32主参数/状态、完整断点恢复、严格最佳/早停和调参隔离。
原生集成测试使用官方 tokenizer/processor 和缩小的随机 CLIP/Mistral，验证两个原生后端、
训练/冻结范围、视觉权重完整加载、多模态长度与生成。它不等于完整7B权重训练验证。

```bash
.venv-vlm-unified/bin/python tools/vlm/prepare_vlm_unified_assets.py --metadata_only
OMP_NUM_THREADS=2 .venv-vlm-unified/bin/python -m pytest -q \
  tests/test_vlm_unified.py tests/test_vlm_unified_native.py
```

`--metadata_only` 仅下载小型配置、tokenizer和处理器；生成的 manifest 明确标为不完整，
正式入口会拒绝将其当成可训练模型。完整模型下载使用不带该选项的命令。

原始实现与模型配置来源：
[LLaVA-Med](https://github.com/microsoft/LLaVA-Med/tree/30697ca50b5c29a8e955c99330b259776aef27b9)、
[LLaVA](https://github.com/haotian-liu/LLaVA/tree/c121f0432da27facab705978f83c4ada465e46fd)、
[医学模型配置](https://huggingface.co/microsoft/llava-med-v1.5-mistral-7b/blob/91bb16c122001ddc9cf1fd36ce1dae09448943a2/config.json)、
[NeXT配置](https://huggingface.co/liuhaotian/llava-v1.6-mistral-7b/blob/f13b6254afb9d96a82e6f568d7a01101923b3ed9/config.json)。

本次LoRA/Prompt统一更新的配置、计划、测试与实际权重状态见[审计记录](audits/vlm_lora_prompt_framework_20261024/README.md)。
