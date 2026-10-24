# VLM 生成与逐题预测记录协议

确定日期：2026-10-22。适用于本项目 LLaVA-Med v1.5 / Mistral-7B 的短答案 VQA 对照。

统一 Full FT/LoRA、Prompt 与三种 Adapter 已通过原生双骨干入口实现本协议；文末保留 legacy 入口差异，历史结果不自动变为统一协议结果。

## 固定生成设置

| 项目 | 统一设置 |
|---|---|
| 解码 | 贪心解码；每一步选择最高概率token |
| 随机采样 | `do_sample=False` |
| Beam search | `num_beams=1` |
| 返回候选数 | `num_return_sequences=1` |
| 最大生成长度 | **`max_new_tokens=64`**；指新增token，不包括输入问题、图像token或可学习Prompt |
| 最小生成长度 | 不强制延长；`min_new_tokens=0` |
| 停止条件 | 遇到tokenizer的EOS提前结束，否则达到64个新token停止 |
| temperature / top_p / top_k | 不参与采样；不能仅写temperature=0而遗漏do_sample和num_beams |
| 重复惩罚 | `repetition_penalty=1.0`；`no_repeat_ngram_size=0` |
| 强制输出规则 | 不强制yes/no或答案类别；不添加答案提取、自动改写、投票或best-of-N步骤 |
| KV cache | `use_cache=True`；同一方法的Prompt/Adapter等条件在一次解码过程中按算法规定保持一致 |
| 模型模式 | `eval()`，关闭训练dropout；采用已确定的统一推理精度 |
| 评估输入顺序 | 固定清单顺序，`shuffle=False`，保留尾批 |
| 评估逻辑batch | 统一入口逐条QA构造上下文与生成；固定清单顺序 |
| 模型选择 | validation与最终G/P/U测试使用相同生成规则；不根据test/U分数更换规则 |

贪心解码消除了采样带来的随机性，但不保证跨GPU型号、软件版本和数值内核逐位一致。需要保存软件版本、模型/分词器版本及完整生成配置。

## 最大生成长度的依据

论文支持固定评价协议，但没有规定所有VQA必须使用同一个token上限。本项目将64确定为短答案生成预算，依据是官方分词器下的源端答案长度检查，而非照抄某篇论文的常数。

使用`microsoft/llava-med-v1.5-mistral-7b`官方tokenizer、`use_fast=False`，对当前SLAKE图像独立协议中六个可见客户端的train/validation答案单独编码，不添加BOS，并预留1个EOS：

| 集合 | 问答数 | 最长答案token数（含EOS） | 超过32 | 超过64 |
|---|---:|---:|---:|---:|
| train | 9,735 | 43 | 7 | 0 |
| validation | 2,103 | 41 | 1 | 0 |

统计覆盖中英文。没有使用可见test或VQA-RAD等U端答案统计来选择长度。分词器文件校验值和语言分项见[长度核查JSON](audits/vlm_generation_length_20261022.json)。

该检查说明32不是足以覆盖所有源端参考答案的上限；64留有余量，但不能保证模型从不生成冗长输出。正式评估需记录`generated_token_count`、`finish_reason`和`hit_length_cap`。达到长度上限不等于语义上必然截断，因此不能把`hit_length_cap`直接解释成真实截断率。

上述检查对应当前SLAKE源端、VQA-RAD外部U协议。若后续改为其他任务或留一域协议，应在实验开始前固定预算，仅用相应源端训练/验证资料检查，不按目标域结果调整。

## 提示模板

沿用官方`mistral_instruct`会话模板，空system prompt，图像位于问题前。由官方conversation与tokenizer构造控制token，不手工重复添加BOS。

对于新统一实验，训练、验证、测试均采用同一简答指令。英文示意：

```text
[INST] <image>
{question}
Answer the question using a single word or phrase. [/INST]
```

中文示意：

```text
[INST] <image>
{question}
请用一个词或简短短语回答问题。 [/INST]
```

英文简答形式有Prismatic/LLaVA的直接依据；中文为本项目的对应适配，应明确记录。保持问题原语言，不翻译参考答案。Open/Closed分组用于评分，不以真实答案或答案内容改变输入提示。

训练时在上述前缀后附真实答案及EOS，仅对答案部分监督；生成时assistant回答为空。可学习Soft Prompt、私有提示和方法规定的动态模块仍按各方法插入，它们与这里固定的文本指令不是同一个对象。

新增短答案指令会改变当前仅使用原问题的输入协议，需使用新的模板版本和实验指纹。旧checkpoint若在新模板下评估，应标明评价协议变化；旧验证分数、最佳轮数和测试结果不能自动沿用。

## 逐题预测保存

参考LLaVA-Med官方评测，将生成与指标计算分开，保存未经EM规范化的逐题输出。建议使用JSONL，并另存一次运行的元数据JSON。

| 字段 | 目的 |
|---|---|
| `sample_id`, `question_id`, `image_id` | 与固定清单稳定对应，区分同图多问 |
| `dataset`, `client_id`, `split`, `language`, `answer_type` | 支持客户端、语言、Open/Closed分项统计 |
| `method`, `seed`, `fold_id`, `round`, `evaluation_role` | 确定所测模型与G/P/U身份 |
| `question`, `prompt_text`, `template_version` | 复现实际输入的硬提示；不得将gold放入生成输入 |
| `generated_token_ids`, `prediction_raw` | 保留原始生成结果；原始字符串在答案提取、大小写/标点规范化前保存 |
| `prediction_normalized`, `gold_raw`, `gold_normalized`, `em_correct` | 复查评分；gold仅用于评分和记录 |
| `generated_token_count`, `finish_reason`, `hit_length_cap` | 区分EOS结束与达到长度上限 |
| `batch_sample_ids` | 记录批次组成（如使用批次相关推理） |
| `checkpoint_id`, `generation_config_id`, `metric_protocol` | 绑定权重、生成配置和评分规则 |

原始token IDs是最终可复核记录。解码文本应避免自动清理空格/标点后才首次保存；可另保留去除结构性特殊token的显示文本。EM继续使用既定[答案规范化协议](../dataset/VLM/ANSWER_NORMALIZATION.md)，不能临时提取第一句、用LLM改写答案或按正确答案选候选。

每次validation保留对应预测，最终加载validation选定的同一checkpoint，完整保存G/P/U测试预测。若无私有参数且G=P，可复用同一份生成结果并记录关联。生成异常必须记录并检查结果完整性，不能静默删除失败样本后计算正式成绩。

建议的目录形式：

```text
predictions/{method}/seed{seed}/{fold_id}/round{round}/
    generation_meta.json
    G_validation.jsonl
    P_validation.jsonl
    G_test.jsonl
    P_test.jsonl
    U_test.jsonl
```

配置元数据还应包含模型和tokenizer校验值、图像处理配置、推理dtype、软件版本、样本顺序、生成参数以及个性化方法的全局模型构造规则。

## 文献与官方代码

1. **Prismatic VLMs，ICML 2024**：[附录B.1](https://arxiv.org/html/2402.07865v1)明确为一致、公平的评估采用greedy decoding；附录A.1说明VQA的简答指令。支持解码和提示的一致性，不规定本项目必须用64tokens。
2. **LLaVA-Med，NeurIPS 2023论文及其官方v1.5实现**：[当前官方评测说明](https://github.com/microsoft/LLaVA-Med#evaluation)对Mistral版本采用`mistral_instruct`、temperature=0.0，并输出answers JSONL。[生成代码](https://github.com/microsoft/LLaVA-Med/blob/main/llava/eval/model_vqa.py)按temperature开关采样，默认num_beams=1，逐题保存question_id/prompt/text/model_id。[会话模板](https://github.com/microsoft/LLaVA-Med/blob/main/llava/conversation.py)明确Mistral模板。当前医学聊天脚本上限为1024，不能引用它声称64是官方医学VQA标准；Mistral v1.5实现也不等同于2023原论文模型配置。
3. **VLMEvalKit**：[2025版本技术报告](https://arxiv.org/html/2407.11691v4)将输入准备、推理、预测后处理和指标计算纳入可复现评价流程。它支持统一记录评价流程的原则，不意味着所有模型/任务采用相同的生成长度。

## 历史兼容代码状态（util/vlm/legacy.py）

- 内部历史模块`util/vlm/legacy.py`及旧`util/vlm/training.py`保留历史32-token配方；当前统一入口`main_vlm.py`使用64个新token。
- [通用生成实现](../network/VLM/llava_med.py)采用`mistral_instruct`，当前未加固定简答后缀。
- 通用HF生成调用显式`do_sample=False`，但没有逐项锁定`num_beams`等完整配置；Prompt/FedPGP/TRIP为手动argmax循环。统一时须保证HF路径与手动路径采用相同停止和logits处理规则。
- [当前评估函数](../util/vlm/training.py)仅返回loss和整体EM，未写出完整逐题预测。数据读取目前也会丢掉qid、q_lang、answer_type等字段，需补充稳定元数据通路。
- 当前统一路径为 `network/VLM/unified.py` 和 `util/vlm/metrics.py`；Adapter共用该生成和记录流程。
