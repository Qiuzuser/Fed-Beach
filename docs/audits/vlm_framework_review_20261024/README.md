# VLM统一框架复核（2026-10-24）

核查范围为 `run_llava_med_benchmark.sh` / `run_llava_next_benchmark.sh` →
`tools/vlm/run_vlm_benchmark.py` → `main_vlm.py` 的13种当前方法。
按本轮用户给定的总体、Full FT、LoRA、Prompt、Adapter与Selective要求复核。
历史精度比较工具及 `util/vlm/legacy.py` 不属于当前统一训练入口。

## 结论与修正

当前默认配方、训练/聚合、G/P/U路由、选模和恢复逻辑未发现新的不一致。
修正了三处失效的参考代码路径：LLM-Adapters、Ditto和FedDG-GA现位于
`archive/reference/VLM/code/Adapter/`，原测试仍查找分类前的位置，导致6项作者代码对照被跳过。
参考文件SHA256仍匹配固定版本；修正后6项全部执行并通过。相关文档中的代码和PDF链接也已同步。
本轮未改变训练算法、数据划分或模型配方。

另发现1条原始空参考答案：SLAKE-EN训练子集的 `SLAKE-EN:train:001622`，
定位到 `SLAKE/english/train.json` 的原始行1622。当前固定57,173条清单保留该条目；
训练时它仅监督EOS，按已声明的归一化协议，评估时空参考答案一律不得分。
留出SLAKE-EN时它也包含在U中。此项是标注质量问题，未推断答案或擅自改变固定划分，
详见[逐条字段核查](qa_fields.json)及[原生编码检查脚本](empty_reference_check.py)。正式数据修订应建立新的清单版本。

完整预训练权重尚未具备：两套7B模型和CLIP视觉塔的 `asset_manifest.json` 均为 `complete=false`。
正式资产预检会拒绝这些不完整资产。本次完成了源码、真实数据、小模型原生路径及完整7B形状检查；
完整7B权重加载、真实训练和GPU显存峰值仍需资产准备完成后验证。

## 公共协议

| 要求 | 核查结果 |
|---|---|
| 两个骨干、13方法 | 注册表与统一入口一致；模型代码revision匹配固定值，官方源码目录无修改 |
| 四客户端留一 | SLAKE-EN、VQA-RAD、VQA-Med 2019、PathVQA；每折3个可见客户端，留出全部QA仅用于U |
| 数据隔离 | 四折真实清单通过；各可见来源的train/validation/test已知group和pixel hash互斥；源端/目标端排除按固定规则执行 |
| 精度 | 非量化；BF16 autocast；可训练主参数、累积梯度、Adam状态及损失/敏感归约FP32；TF32关闭；冻结参数可存储为BF16 |
| Projector | 完整1024→4096→4096、GELU及bias，保留预训练初值；共享/私有例外按方法记录 |
| 图像 | 官方处理器一次/255与指定CLIP标准化；Med确定性补正方形后336²、576 patch tokens；NeXT保留AnyRes/spatial_unpad及原生image_newline |
| 提示 | 官方mistral_instruct、单一image标记与原生回答边界；统一中英文短答指令；不增加示例或按真实答案改模板 |
| 序列 | 多模态展开后限制4096；Soft Prompt计入长度；为生成预留64；超长报样本ID并拒绝，不静默截断图像序列 |
| 任务与累积 | Open/Closed均自回归生成；仅答案与EOS监督，其余−100；64个micro-batch按有效回答token总数归一化，尾窗口按实际token数 |
| 解码 | 逐QA greedy、单beam/单答案、最多64新token、EOS提前停；eval关闭dropout；KV cache延续首次prefill，后续不重复插入Prompt/重新路由 |
| 评估与选模 | All/Open/Closed及样本数；G/P按可见客户端宏平均；G/U方法用G_val，P方法用P_val；同一最佳checkpoint报告G/P/U/O |
| 保存与早停 | 未舍入严格新高保存、平局保早；stop_ref仅严格超过0.001才重置；默认最少50/最多200轮、patience40、逐轮验证、每10轮及结束保存latest |
| 调参与汇总 | 每方法/骨干/折三档LR；只用可见validation；胜出试验才运行test/U；四折不完整标partial，搜索成本单列 |
| 原始预测 | JSONL逐QA保存样本/图像/来源/语言/题型、骨干/方法/种子/折/轮/checkpoint、完整文本提示及Prompt元信息、raw/normalized答案、参考答案、EM、token IDs/数量/停止原因/长度上限 |
| 通信与成本 | 普通FedAvg按实际保留训练QA数加权；额外G模型下发、FedSA B上传、GA反馈、选层/掩码通信按方法统计；私有状态不作为训练共享参数 |

没有某种题型的客户端不进入该题型准确率的宏平均分母；记录样本数与有效客户端数。
U没有该题型时返回None，相应O也不构造虚假的零分。总体All均使用完整评估数据。

## 四类微调与全参数范围

| 范式 | 已核查实现 |
|---|---|
| Full FT | 视觉塔、Projector、Mistral原始参数均设为可训练，覆盖原生视觉no_grad封装以恢复梯度；默认CPU保存FP32 Adam副本/状态 |
| LoRA | 32层×Q/K/V/O/gate/up/down，共224目标；GQA K/V输出1024、Q/O为4096；独立A/B，rank16或4×rank4，scale1、dropout0、B零初始化；Projector无LoRA且完整训练 |
| Prompt | 单次浅层16×4096，位于完整图像序列后；同步mask/position/−100标签；σ与直接提示对齐、U/V非零正态初始化、专家独立；所有原始LLM/CLIP参数冻结 |
| Adapter | 32个FFN输出Adapter；4096→256→4096、Tanh、无bias/额外LN、scale1、输入dropout0.05；上下投影Normal(0,0.02)，位于down_proj后/外残差前 |
| Selective | 仅原始LLM块参数与Projector；Layer FT每客户端每轮2完整Block，训练梯度探测与服务器联合选择；FedSPU固定轮内掩码、每轮重采样；SPIDER最后2个Block及Projector保留软掩码与固定预训练锚点 |

LoRA/Prompt/Adapter客户端AdamW状态跨轮保留；Selective每客户端每轮重建AdamW，累计步数与3% warmup＋cosine不重启。
LoRA/Prompt主学习率1e-4，Adapter 5e-5，Projector 2e-5；Selective两组均2e-5；betas=(0.9,0.999)、eps=1e-8、wd0、联合梯度裁剪1.0。

方法特有状态均保留：

- FedSA共享A＋Projector；B私有；G/U使用可见B临时等权平均，不回写私有状态。
- PromptFL提示等权、Projector按QA数；FedPGP仅共享σ与Projector，U/V私有；TRIP对应专家按QA数聚合，路由键固定。
- Ditto的w、v均含完整Adapter＋Projector，参数及优化器独立；仅w聚合，P使用v的私有Projector。每分支各1 epoch，成本计双分支。
- FedDG-GA相同动态权重作用于Adapter和Projector，只使用可见validation，反馈影响下一轮。
- Layer FT只在选中该Block的客户端间归一化聚合，广播并集后P=G；FedSPU保留完整私有LLM历史，P取部分广播后的状态；SPIDER包含回退到锚点的坐标一起聚合，P=G。

全参数的一个结构性说明：沿用原生倒数第二层视觉特征时，CLIP末层/后归一化等未进入损失通路的参数不会获得梯度。
它们仍在允许训练范围内；不改动指定的视觉特征层或凭空增加辅助损失来制造梯度。原框架文档已明确这一点。

## 完整7B配置的参数量

依据两个固定模型配置，在meta设备构建完整32层参数结构，验证范围及数量，未载入7B预训练权重。
两种骨干的下表PEFT参数量相同；NeXT原始模型额外包含4096个image_newline参数，PEFT期间冻结。

| 方法 | 每客户端可训练/活动参数 |
|---|---:|
| 三种LoRA（含Projector） | 62,922,752 |
| PromptFL（含Projector） | 21,045,248 |
| FedPGP（含σ、单客户端UV、Projector） | 21,061,696 |
| TRIP四专家（含Projector） | 21,241,856 |
| FedAvg-Adapter / FedDG-GA | 88,088,576 |
| Ditto双分支总量 | 176,177,152；单次推理分支88,088,576 |
| Layer FT每轮2 Block＋Projector | 457,203,712 |
| FedSPU活动LLM＋Projector | 457,252,864；校准神经元比例0.25 |
| SPIDER候选2 Block＋Projector | 457,203,712 |

完整Projector为20,979,712个参数。FedSPU与两Block预算的微小差异来自保留原生神经元粒度及一维RMSNorm，
不强行声称三种Selective等参数量；活动量、候选量、累计触及量分别记录。
Meta检查临时绕过NeXT构造器的视觉权重立即加载开关，并附加同配置的meta视觉塔；仅用于形状核查，不修改实际模型加载逻辑。

## 验证证据与限制

- [初次回归](regression_initial.txt)：298通过、6项参考路径缺失而跳过；[修正后补测](reference_checks.txt)：6项全部通过。本轮共验证304个不同测试项。
- 其中16个原生后端子进程测试覆盖两个骨干×13方法共26组合，使用官方源码、真实Tokenizer/Processor和小型随机权重模型，检查BF16/FP32、图像展开、梯度、生成和超长拒绝；这些不是完整7B权重性能测试。
- [完整参数结构：Med](architecture_llava_med.json)、[NeXT](architecture_llava_next.json)及[形状核查脚本](architecture_check.py)。
- [26组默认配置及真实四折数据检查](protocol_and_data.json)：U依次包含7,033 / 2,248 / 15,292 / 32,600条QA；源端排除和训练权重使用各折实际保留QA。
- [官方代码版本、依赖与资产状态](asset_readiness.json)、[实际处理器归一化检查](image_processor.json)。
- [空参考答案的Med原生编码结果](empty_reference_llava_med.json)、[NeXT原生编码结果](empty_reference_llava_next.json)。
- [验证命令与汇总](verification.json)。

未启动正式训练，也未下载或重新划分数据。完整7B训练、预训练权重数值验证和GPU部署峰值仍待权重准备后进行。
