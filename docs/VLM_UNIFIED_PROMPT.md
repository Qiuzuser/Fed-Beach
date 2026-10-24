# VLM 双骨干 Prompt 统一框架

协议 `vlm_mistral_prompt_fp32_v2`，训练入口 `main_vlm.py`，实验入口见[双骨干启动说明](VLM_LAUNCHERS.md)。
支持 LLaVA-Med v1.5-Mistral-7B 和 LLaVA v1.6-Mistral-7B / NeXT，各自执行四次留一并报告四折均值。

**三种方法均完整训练并共享预训练Projector。** 默认即为trainable，不再要求选择冻结/训练分支；
`--prompt_projector frozen`被拒绝。旧v1的冻结Projector或平均选模配置不能按v2继续训练或混合汇总。

| 方法 | 本地提示 | 共享提示聚合 | Projector | 选模X | G/U与P |
|---|---|---|---|---|---|
| PromptFL-LLaVA† | context[16,4096] | 客户端等权平均 | 按训练QA数加权 | G_val | 广播后P=G |
| FedPGP-LLaVA† | sigma＋U@V，默认rank4 | sigma按训练QA数加权；U/V私有 | 按训练QA数加权 | P_val | G/U仅sigma，P为广播后sigma＋本地U/V |
| TRIP-LLaVA† | 固定路由加权合成提示专家 | 同编号专家按训练QA数加权 | 按训练QA数加权 | G_val | 广播后同一专家库，逐QA路由，P=G |

G/P平均仅记录为诊断项；不使用test、U或O调参、选模及早停。
PromptFL的等权例外只作用于提示，不能将其Projector一并等权。

## 结构、初始化及梯度

冻结CLIP Vision Encoder、Mistral全部原始参数（embedding、Blocks、最终RMSNorm、lm_head）和NeXT image_newline。
保持词表，不新增分类头、LoRA或Adapter。Projector保持预训练1024→4096→4096、GELU及原有两层bias，不重新初始化。
启动时校验完整Projector结构。

只插入一次浅层输入提示，不采用逐层提示或可训练KV Prefix：

```text
原生指令前缀 → 完整原生Image Tokens → 16个Soft Prompt → Question/Assistant边界 → Answer/EOS
```

每条QA实际插入16个有效token，维度4096，dropout=0。
保留特殊token次序，插入后同步调整attention mask、position IDs、labels；提示标签为−100。
先取有效序列再按骨干原生padding方向填充，NeXT的AnyRes/spatial_unpad及image_newline完整位于提示前。
多模态展开后上限4096，包含这16个token；推理另预留64个新token，超长明确报错、不静默截断视觉序列。

PromptFL context与FedPGP共享sigma用同一Normal(0,0.02)初值。
FedPGP的U[16,4]、V[4,4096]独立、非零Normal(0,0.02)初始化；TRIP默认4个独立专家，各有16个token。
专家通过加权求和得到16个token，不拼接为64个token，也不把16个token平分给4个专家。
同一方法各客户端复制相同初值，专家编号、固定正交路由键一致。初始化使用独立CPU随机数生成器。

| 方法 | 共享提示参数 | 私有提示参数/客户端 | 共享Projector | 本地可训练总数 |
|---|---:|---:|---:|---:|
| PromptFL | 65,536 | 0 | 20,979,712 | 21,045,248 |
| FedPGP（rank4） | 65,536 | 16,448 | 20,979,712 | 21,061,696 |
| TRIP（4专家） | 262,144 | 0 | 20,979,712 | 21,241,856 |

CLIP可无梯度提取特征，Projector正常反传；冻结LLM保留对提示和Projector输出的梯度通路。
提示、私有因子、专家、Projector的主参数、累积梯度、AdamW一二阶矩持续FP32。
启用BF16 autocast，提示以可微转换进入LLM；CE、余弦、KL等敏感计算为FP32，TF32关闭。
冻结模块关闭dropout，激活重计算沿用公共实现。

## 优化、附加目标与客户端状态

AdamW：全部提示/因子/专家lr=1e-4、Projector lr=2e-5，betas=(0.9,0.999)、eps=1e-8、weight_decay=0。
两组均按客户端累计更新步数做3% warmup＋cosine，跨轮不重启；所有可训练参数联合裁剪范数1.0。
每客户端独立保存一二阶矩和step，跨轮、聚合和广播均保留，不聚合优化器。
固定路由键不进入优化器；FedPGP私有U/V不上传，也不被广播覆盖。

每客户端每轮1个完整epoch；micro-batch2×累积64，有效batch128，尾批/尾窗口按实际大小处理。
Open/Closed均生成答案，仅答案/EOS参与CE，其余标签为−100；CE按累积窗口有效答案token总数归一化。

保留本项目已有的生成式VQA附加目标：

- PromptFL使用答案CE。
- FedPGP使用个人分支答案CE及提示对比项，默认mu=1、T=0.5、rank4。
  对比logits为`[cos(anchor,shared), cos(shared,personal)]/T`，第一项为正例。
  表示取最后一个无答案上下文位置；共享/参考分支进入LLM前截去答案。
  对比项按窗口QA数归一化，使用独立FP32辅助梯度缓冲，避免长答案给对比项额外权重。
- TRIP使用答案CE及`lambda * KL(prompt || frozen_reference)`，默认lambda=1、温度1。
  教师/学生按同一因果答案token对齐，KL与CE均按有效答案token数归一化。

附加目标是带†的VQA迁移设置，不声称原始CLIP论文直接规定相同LLaVA目标；系数写入实验身份。

## 固定参考、路由与生成

FedPGP/TRIP保存独立冻结的预训练Projector副本，配合冻结CLIP和原始LLM构造无提示参考。
教师不使用当前已训练Projector，不复制整个7B骨干。其固定参数完整保存/核验，驻留成本单列。

TRIP路由保留原方法的冻结CLIP最后层tokens（含CLS）；LLM主视觉路径仍使用官方倒数第二层patch特征。
NeXT对同一QA的官方AnyRes视图tokens拼接后路由，不混合不同QA。
默认4专家、训练/推理容量1/2、聚类100次；聚类与余弦/Hungarian匹配采用CPU FP32。
固定键和专家编号保持一致；缓存仅保存确定性计算结果，恢复时清空重算。

每题prefill只插入一次提示并确定一次路由，后续生成复用KV cache，不重新选择专家。
Greedy：do_sample=False、num_beams=1、num_return_sequences=1、max_new_tokens=64；
遇EOS提前结束，否则最多64个新token，repetition_penalty=1、no_repeat_ngram_size=0，不使用采样参数。
使用eval，逐题构造上下文，所有方法沿用同一语言对应的固定简答指令及官方mistral_instruct模板。

## 公共数据、选模及输出

沿用[双骨干公共设置](VLM_UNIFIED_FULL_LORA.md)：固定原生模型/视觉塔/Tokenizer/处理器/代码版本及权重SHA256，
RGB、Med补正方形336/576视觉token，NeXT保留AnyRes/spatial_unpad，官方一次/255与CLIP归一化，无随机在线增强。
SLAKE-EN、VQA-RAD、VQA-Med2019、PathVQA各一客户端，固定约7∶1∶2清单，逐折源/目标重叠排除。
留出库全部合规QA仅用于U，不参与训练或选型。

每轮本地训练、聚合、广播后验证；最多200轮、最低50轮、40次无显著改善早停。
未舍入严格新高立即保存best，平局保留较早轮；min_delta=0.001仅控制stop_ref和早停计数。
last每10轮及结束/早停补存。共享参数、每客户端私有因子/独立优化器/累计步数、固定键/教师、RNG、
选模器、成本及数据/模型/代码身份都保存，恢复前核验完整性；缺失moments不能静默从零继续。

G/P对可见客户端宏平均，U评价留出库全部数据，O=(G+P+U)/3；按各自X选中的同一checkpoint报告All/Open/Closed及样本数。
最终跨4折平均，不足4折标记partial。
逐题JSONL包含样本/图像/客户端/题型/语言、骨干/方法/种子/折/轮/checkpoint、完整问题与提示、
原始及规范化输出、参考答案/EM、生成token IDs/数量/停止原因/长度上限。
另存16个提示token的插入位置、shared/personal模式、TRIP路由权重及实际视觉token数。

Params报告原始计数及M(%)；通信包含FP32共享提示和全部Projector上下行，私有因子、固定键及优化器不作为逐轮载荷。
报告最佳/停止轮各自成本、全部LR搜索成本、GPU allocated/reserved峰值；附加教师调用数与固定参数成本单列。

## 运行

统一使用两个[固定骨干shell入口](VLM_LAUNCHERS.md)，方法选择为`prompt`。
每个骨干默认四折、三档学习率，共36次候选训练；两个模型分别运行并报告。

```bash
# 预览，不训练；可从任意工作目录使用脚本的绝对路径
bash run_llava_med_benchmark.sh 0 prompt all --plan_only
bash run_llava_next_benchmark.sh 1 prompt all --plan_only

# 正式执行；完整权重及数据准备就绪后使用。重复命令恢复兼容checkpoint。
bash run_llava_med_benchmark.sh 0 prompt all
bash run_llava_next_benchmark.sh 1 prompt all

# 只运行一个留出折；显式单LR诊断
bash run_llava_med_benchmark.sh 0 prompt 0 --single_lr --plan_only
```

`all`作为方法选择时运行全参数与四范式共13方法，每骨干52折实验/156次候选训练。
可以用具体方法名替代范式名；`--seed`、`--assets`、`--data_root`、`--split_dir`、`--output_root`控制公共配置。
默认结果仍为`result/VLM/<范式协议版本>/<骨干>/<方法>/unseen<折>_seed<种子>/`，
各范式目录保留`summary.json/csv/md`；候选LR由可见validation选择，所选状态才运行test/U。
旧分散shell和Python队列已经删除，训练后端保留；源码指纹不一致的旧checkpoint不能强行恢复。
模型资产需完整，小模型功能验证不是完整7B医学问答实验。

