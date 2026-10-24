# VLM Adapter 统一框架

当前协议为 `vlm_mistral_adapter_fp32_v2`，包含三个方法、两个骨干、四个留一折。
统一入口是 `main_vlm.py`，完整队列由[两个骨干入口](VLM_LAUNCHERS.md)调度。

| 实验角色 | 方法 | 算法名 | 聚合与广播 | 选模 X | G / P / U |
|---|---|---|---|---|---|
| Global | FedAvg＋Adapter–LLaVA† | `fedavgadapter_vlm` | 全部Adapter＋Projector按训练QA数加权 | G_val | 广播后全局模型，P=G |
| P | Ditto–Adapter–LLaVA† | `ditto_vlm` | 仅上传分支w按训练QA数加权；完整私有v_i保留 | P_val | G/U使用全局w，P使用本地v_i |
| U | FedDG-GA–Adapter–LLaVA† | `feddgga_vlm` | GA动态权重同时作用于全部Adapter和Projector | G_val | 广播后全局模型，P=G |

**按最新总体要求，G/U方法使用G_val，P方法使用P_val。** `balanced_val=(G_val+P_val)/2`
只作诊断记录，不选模型、不决定早停。旧v1使用平均选模，保留原结果目录；其检查点不能按v2继续训练或混合汇总。

## 骨干与固定输入

医学模型为 LLaVA-Med v1.5-Mistral-7B，通用模型为 LLaVA v1.6-Mistral-7B / NeXT，分别训练、报告。
两者均为 CLIP ViT-L/14-336＋两层GELU Projector＋Mistral-7B，没有CLIP文本塔。
模型、视觉塔、Tokenizer、处理器和官方源码版本固定在 `util/vlm/protocol.py`；
正式启动校验本地权重文件SHA256、提交版本、模型结构、完整加载信息及非量化配置，不隐式下载权重。

| 项目 | 公共配置 |
|---|---|
| 客户端 | C0 SLAKE-EN、C1 VQA-RAD、C2 VQA-Med 2019、C3 PathVQA |
| 留一 | 每折3个可见客户端、1个未见客户端，共4折；使用固定约7∶1∶2分组清单和逐折源/目标重叠排除 |
| U隔离 | 留出库全部合规QA仅在选定模型后用于U；不用于本地训练、GA反馈、调参或早停 |
| Med图像 | RGB、确定性居中补正方形、官方336×336处理、倒数第二层patch特征，576个视觉token |
| NeXT图像 | RGB、保留官方AnyRes网格和spatial_unpad，倒数第二层patch特征，逐样本记录实际视觉token数 |
| 归一化 | 官方处理器执行一次/255及mean=[0.48145466,0.4578275,0.40821073]、std=[0.26862954,0.26130258,0.27577711] |
| 增强 | 无在线随机裁剪、翻转、颜色增强或问答改写 |
| 模板 | 官方mistral_instruct，保留图像标记与回答边界；英文追加“Answer the question using a single word or phrase.”，中文追加“请用一个词或简短短语回答问题。” |
| 序列 | 多模态展开后长度4096，包含视觉和文本；训练含答案/EOS，推理预留64个新token；超长带样本ID报错，不静默截断 |
| 任务 | Open/Closed均生成答案；仅答案/EOS的标签参与因果CE，其余位置为−100 |

## 统一Adapter结构

Mistral全部32层，每层1个独立Bottleneck Adapter，位于FFN的down_proj输出后、外侧残差相加前。
令x为Attention残差之后的hidden state：

```text
u = FFN(RMSNorm(x))
delta(u) = W_up @ Tanh(W_down @ Dropout(u))
y = x + (u + delta(u))
```

实现包装down_proj并返回u+delta(u)，原生Decoder只执行一次外侧残差。
训练、验证及带KV缓存的自回归生成使用同一模块。

| 项目 | 固定配置 |
|---|---|
| Adapter | Linear(4096,256) → Tanh → Linear(256,4096) |
| bias / 新归一化 / scale | 两层均无bias，无新增LayerNorm，scale=1 |
| dropout | 输入p=0.05，本地训练开启，验证/测试/生成关闭 |
| 初始化 | 两层均Normal(0,0.02)，上投影不置零；方法、客户端共享相同初值；初始化使用独立CPU随机数生成器 |
| 可训练参数 | 32个Adapter的64个权重矩阵＋完整预训练Projector |
| 冻结参数 | CLIP、Mistral原始Attention/FFN/块内RMSNorm、embedding、最终RMSNorm、lm_head及NeXT image_newline |
| Projector | 完整1024→4096→4096、GELU、原有weight/bias，不重新初始化；插入前检查完整形状和结构 |
| 分类头 / 词表 | 不新增分类头，保留原词表 |

冻结CLIP可无梯度提取特征；冻结Mistral仍保留到Adapter/Projector的梯度通路。
仅Adapter开启训练dropout；激活重计算保留RNG，前向与反向重计算使用一致的dropout掩码。
Ditto的两条Adapter/Projector分支初值相同、独立存储，原始冻结骨干复用。

## 精度、优化与预算

- 非量化BF16 autocast；可训练参数、梯度累积及AdamW一二阶矩始终FP32；损失和敏感归约FP32，TF32关闭。
- Adapter输入dropout保持FP32，两次Linear使用BF16 autocast，增量转换到原FFN输出dtype后相加。
- AdamW：Adapter lr=5e-5、Projector lr=2e-5，betas=(0.9,0.999)、eps=1e-8、weight_decay=0。
- 3% warmup＋cosine，按客户端累计优化步数连续推进，跨度由最大通信预算确定，跨轮不重启；联合梯度范数裁剪1.0。
- 每客户端每轮完整1个epoch；Ditto的w和v_i各1个完整epoch。micro-batch=2、累积64，有效batch128；尾批/尾窗口保留。
- 每个累积窗口先汇总答案CE梯度，再除以窗口有效答案token总数；不将不同长度micro-batch的平均loss直接等权平均。
- 每客户端、每分支独立维护优化器及step，跨轮保留，广播不覆盖优化器，不聚合其状态。

FedAvg只有公共答案CE。Ditto的私人目标另加 `lambda/2 * sum(||v_i-w_t||²)`，默认lambda=1；
锚点是轮初全局w_t，包含Adapter及完整Projector。CE梯度归一化后加一次近端梯度，再裁剪和AdamW更新。
上传分支无近端目标；私人分支数据顺序/dropout使用独立随机流，不改变共享分支的随机性。
详见[Ditto实现](VLM_DITTO_ADAPTER.md)。

FedDG-GA初始对3个可见客户端等权。每轮本地训练后，在源validation计算本地All EM；
聚合广播后复用G_val对应的各客户端All EM，按作者发布的accuracy分支调整**下一轮**聚合权重，默认步长0.2。
同一动态权重用于Adapter和Projector，不另乘QA样本权重，不重聚合当前轮，不新增训练损失。
原论文/代码的公式差异、零gap处理及线性步长规则见[GA实现](VLM_FEDDG_GA_ADAPTER.md)。

## 选模、早停及恢复

默认最大200轮，最少50轮；每轮本地训练、聚合、广播全部完成后验证。
FedAvg/FedDG-GA的X是可见客户端All EM的G_val宏平均；Ditto的X是P_val宏平均。
同一X同时用于学习率候选选择与轮次选择，不使用test、U或O选模。

1. `best_X`：只要未四舍五入的 `X > best_X`，立即保存完整best；平局保留较早轮。
2. `stop_ref`：仅当 `X > stop_ref + 0.001` 更新参考并清零计数；否则计数加1。
3. 至少完成50轮且累计40次验证未达到上述显著改善时早停；小于0.001的新高仍保存best。
4. 每10轮保存last，正常结束、早停及受控暂停时补存；恢复选择best/last中轮次较新的完整状态。

检查点包括全局参数、各客户端/分支FP32 Adam矩及累计step、数据/增强与训练RNG、选择器、成本、模型/数据/源码身份。
Ditto另存完整私人Adapter/Projector，GA另存动态权重及反馈链。冻结基座通过固定权重及校验值恢复。
恢复前校验全部参数、FP32 moments、形状、Adam step、学习率进度、训练与通信计数；缺失状态直接拒绝。
所有检查点均在完整轮末保存；GA反馈未完成或Ditto分支未完成时不能保存完整可恢复状态。

## 生成、指标与原始预测

Greedy：do_sample=False、num_beams=1、num_return_sequences=1、max_new_tokens=64；
遇EOS停止，否则生成到64个新token；无采样temperature/top_p/top_k，repetition_penalty=1、no_repeat_ngram_size=0。
使用eval并关闭训练dropout，逐条QA构造条件，不在不同客户端之间共享上下文。

Normalized EM报告All/Open/Closed和样本数。G/P先对当前折可见客户端宏平均，U评价留出库全部保留QA，
O=(G+P+U)/3。每折在自身argmax X对应的同一完整checkpoint报告G/P/U，再对4折平均；不足4折标记partial。

每题JSONL保留样本ID、图像、客户端、题型、语言、模型、方法、种子、折、轮次、checkpoint、问题、完整提示、
原始及规范化输出、参考答案、EM、生成token IDs/数量、停止原因和是否达到长度上限；同时记录视觉及文本长度。

## 参数与效率报告

| 方法 | Adapter | Projector | 客户端逻辑可训练参数 | 单次推理使用 |
|---|---:|---:|---:|---:|
| FedAvg / FedDG-GA | 67,108,864 | 20,979,712 | 88,088,576（约88.1M） | 88,088,576 |
| Ditto（两分支合计） | 134,217,728 | 41,959,424 | 176,177,152（约176.2M） | 88,088,576 |

百分比以运行时原始完整模型参数量为分母，采用88.1M(1.16%)这类格式，不强制固定百分比。
Ditto额外报告单分支推理量和物理模型复用量，CPU私人状态及optimizer独立保存，不将其误算为零参数成本。

每客户端每轮单向FP32 Adapter＋Projector载荷为352,354,304 bytes；训练上传、广播均计入，
Ditto只传w，GA另计两个FP64分数/客户端/轮（3客户端共48 bytes）。基座首次部署及本地checkpoint I/O不计通信。
分别报告达到最佳轮、实际停止及全部学习率搜索的通信成本；GA额外验证QA与时间单列。
GPU峰值allocated/reserved按实际运行记录，包含训练及评价。
Rounds报告argmax X和停止轮，不把“各自最佳轮”解释为达到同一目标性能的速度。

## 运行与输出

统一使用两个[固定骨干shell入口](VLM_LAUNCHERS.md)，方法选择为`adapter`。
每个骨干默认四折、三档学习率，共36次候选训练；两个模型分别运行并报告。

```bash
# 预览，不训练；可从任意工作目录使用脚本的绝对路径
bash run_llava_med_benchmark.sh 0 adapter all --plan_only
bash run_llava_next_benchmark.sh 1 adapter all --plan_only

# 正式执行；完整权重及数据准备就绪后使用。重复命令恢复兼容checkpoint。
bash run_llava_med_benchmark.sh 0 adapter all
bash run_llava_next_benchmark.sh 1 adapter all

# 只运行一个留出折；显式单LR诊断
bash run_llava_med_benchmark.sh 0 adapter 0 --single_lr --plan_only
```

`all`作为方法选择时运行全参数与四范式共13方法，每骨干52折实验/156次候选训练。
可以用具体方法名替代范式名；`--seed`、`--assets`、`--data_root`、`--split_dir`、`--output_root`控制公共配置。
默认结果仍为`result/VLM/<范式协议版本>/<骨干>/<方法>/unseen<折>_seed<种子>/`，
各范式目录保留`summary.json/csv/md`；候选LR由可见validation选择，所选状态才运行test/U。
旧分散shell和Python队列已经删除，训练后端保留；源码指纹不一致的旧checkpoint不能强行恢复。
模型资产需完整，小模型功能验证不是完整7B医学问答实验。

