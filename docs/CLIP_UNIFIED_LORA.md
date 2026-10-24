# CLIP双骨干LoRA统一框架（含可选全参数基线）

版本`clip_isic_dual_unified_v1`，入口为`main_clip.py`及两个模型脚本
`run_biomedclip_benchmark.sh`、`run_openai_clip_benchmark.sh`，第二参数`lora`选择三种LoRA方法。
LoRA启动器默认运行FedAvg+LoRA（FedLoRA）、FedSA-LoRA†、FedAvg+PEGO-CLIP†，
分别使用BiomedCLIP和OpenAI CLIP ViT-B/16；`full_lora`可显式加入FedAvg全参数基线。
历史 `main_leave_one_out.py` 的配方保持独立，不作为本次统一实验设置。

| 范式位置 | 方法 | CLI | 训练共享 / 私有 | 选模指标 |
|---|---|---|---|---|
| G | FedAvg+LoRA | `fedavglora`（`fedlora`别名） | A/B均按训练样本数聚合 | G_val |
| P | FedSA-LoRA† | `fedsalora` | 聚合A；客户端保留B | P_val |
| U | FedAvg＋PEGO-CLIP† | `fedpego` | 同一投影、同一组编号的A/B分别聚合 | G_val |

## 公共设置

| 项目 | 本版本配置 |
|---|---|
| 医学骨干 | BiomedCLIP ViT-B/16＋PubMedBERT，原生文本长度256 |
| 通用骨干 | OpenAI CLIP ViT-B/16，原生文本长度77，保留QuickGELU及原生EOS池化 |
| 权重身份 | 官方公开资源固定revision/文件SHA256；训练只读取本地已校验资产，不自动下载替代权重 |
| 数据 | Fed-ISIC2019已清理v2病灶/重复关系分组划分，六客户端、八类、23,170张 |
| 划分 | 固定train/validation/test=16,219/2,317/4,634；六次留一，每折五个可见客户端全部参与 |
| 八类候选 | MEL、NV、BCC、AK、BKL、DF、VASC、SCC；每个客户端始终输出8类logits |
| 分类损失 | 无类别权重、无label smoothing、mean归约的CE，直接输入原始logits |
| 图像 | RGB，整图直接双三次缩放224²、antialias；不中心/随机裁剪 |
| 归一化 | /255后仅一次CLIP mean/std：[.48145466,.4578275,.40821073] / [.26862954,.26130258,.27577711] |
| 训练增强 | 缩放后独立水平/垂直翻转p=.5；旋转±15°、双线性、不expand、填充(123,117,104)；亮度/对比度[.9,1.1] |
| 评估增强 | 只RGB、缩放、归一化，无随机增强/测试集成 |
| 类别文本 | `This is a dermoscopic image of {class_name}.`；两骨干使用同一完整英文类名 |
| 原生文本路径 | 保留各自tokenizer、padding/attention mask、位置编码、池化、图文投影；文本特征逐次动态计算 |
| 分类头 | 原生L2归一化图文特征的缩放余弦相似度；不新增随机分类头 |
| logit_scale | LoRA冻结原值，使用exp(logit_scale)；Full FT包含该原始可训练参数，不重置为100 |
| 精度 | 非量化FP32；显式禁用AMP/autocast与CUDA matmul/cuDNN TF32；AdamW矩为FP32 |
| 随机性 | 初始化、shuffle、图像增强分别控制；增强由seed/轮次/客户端/图像ID确定，模型随机性不改变数据增强 |
| 本地预算 | batch32、每轮1个完整epoch、自然类别分布打乱、保留尾批；这四个方法不使用batch内图文对比损失 |
| 最大预算 | 200通信轮，每轮聚合/广播后验证；至少50轮，patience40 |
| 最佳与停止 | 未四舍五入的验证分数任何严格新高均保存，平局较早轮；min_delta=.001仅控制早停计数清零 |
| Checkpoint | 最佳完整状态立即保存；最新状态每10轮及结束保存；恢复共享/私有参数、AdamW矩/step、日程、随机/数据状态及早停状态 |
| BACC | 先计算各客户端真实标签中存在类别的宏平均召回，再对可见客户端宏平均；记录8类support、召回及混淆矩阵，缺失类召回为null |
| 最终测试 | 选定checkpoint后计算G/P/U/O；U使用留出客户端全部清理后数据，评估变换固定 |

选模和早停使用两个独立条件：`X_val > best_X`立即保存最佳；只有`X_val > stop_ref + .001`
才更新stop_ref并清零早停计数。小于等于.001的严格进步可以保存新最佳，但不重置早停计数。
验证分数始终使用未四舍五入值；六折结果对各折G/P/U/O等权平均。

BCN、HAM_vidir_molemax、HAM_vidir_modern、HAM_rosendahl、MSK、HAM_vienna_dias的编号保持0–5。
每客户端train/validation/test分别为8655/1236/2473、2762/394/789、2342/335/669、
1581/226/452、573/82/164、306/44/87；不重新划分或写回原始Parquet。

## 全参数与LoRA

| 项目 | Full FT | 三个LoRA方法 |
|---|---|---|
| 训练范围 | 两塔全部原始参数，包括Embedding、norm、图文投影及logit_scale | 仅Q/K/V的独立A/B；所有原始参数及bias冻结 |
| 位置 | 原始模型全量 | 两塔各12层×Q/K/V，共72个投影；不注入O/MLP/最终投影 |
| Rank/scale | 不适用 | 普通/FedSA r=α=16；PEGO四组×rank4，每组scale=1，增量直接相加 |
| 初始化 | 对应骨干原始预训练参数 | A=Kaiming uniform(a=√5)、B=0；普通/FedSA共用A初值，PEGO按行拆为四份，各组独立存储 |
| 参考优化器 | AdamW，lr=1e-5、wd=.05 | AdamW，lr=2e-4、wd=.01 |
| 共同优化参数 | betas=(.9,.999)、eps=1e-8；每客户端跨轮保留状态，广播不清零 | 同左，两塔/各因子同学习率 |
| 日程 | 本地步连续余弦，eta_min=1e-6；周期=200×本地每轮步数；无warmup/裁剪 | 同左，跨轮不重启 |
| 原始dropout | 沿用骨干训练模式 | 冻结骨干保持eval，LoRA dropout=0，保留梯度通路 |
| 额外目标 | 无 | PEGO保留Preserve＋Diversify，λ=1e-3；覆盖72个投影 |

全参数优化器未在需求中单独给出，当前采用**项目预设**AdamW、参考lr=1e-5、wd=.05，
并纳入同样的三档LR搜索；可通过单实验入口的`--lr/--weight_decay`显式设置独立配置。
该基线是FedAvg双塔CE微调，参数范围参考[FLYP论文](https://openaccess.thecvf.com/content/CVPR2023/papers/Goyal_Finetune_Like_You_Pretrain_Improved_Finetuning_of_Zero-Shot_Vision_Models_CVPR_2023_paper.pdf)，
不把公共CE目标描述为原FLYP图文对比目标的复现。

| 骨干 | Full FT参数 / 百分比分母 | 每个LoRA方法参数 | Params显示 |
|---|---:|---:|---|
| BiomedCLIP | 195,902,721 | 1,769,472 | 1.77M(0.90%) |
| OpenAI CLIP ViT-B/16 | 149,620,737 | 1,474,560 | 1.47M(0.99%) |

相同骨干内三个LoRA预算一致；两个骨干文本隐藏维度不同，因此相同rank不产生相同绝对参数量。
原生timm融合QKV、BERT独立Linear、OpenAI MultiheadAttention融合in_proj_weight均通过
独立Q/K/V权重增量接入，保持原生attention forward。训练和通信保存显式A/B，不永久合并到W0。
`lora_layout.json`逐投影记录输入/输出维度、组rank、单位scale及A/B数量；结果文件和checkpoint契约也保存该清单。
普通/FedSA为144个A/B张量，PEGO为576个；两塔各36个目标。该清单由实际模块生成，不从配置估算。

## PEGO原生目标与计算

以D_g=B_g A_g表示某投影的第g组增量，保留
`CE + .001 × Σ_projection [Σ_g sum(abs(W0 D_gᵀ)) + Σ_g<h sum(abs(D_g D_hᵀ))]`。
采用[PEGO发布代码](https://github.com/JudgingH/PEGO/blob/fb8700b4b92b0db168e1fb56b54d1631026c4f11/domainbed/algorithms/algorithms.py)
的转置方向和元素L1总和，不按组、层或参数数归一化，不跨投影配对。
正则、敏感归约和反向均为FP32；逐投影重计算正则中间张量，保持同一损失与梯度，峰值显存包含这部分实际计算。
独立组直接求和，初始rank16的A按行拆成四个独立rank4存储，B全零。
本框架的两塔Q/K/V、AdamW、学习率和连续余弦采用本次统一配方，与原发布实验的任务/训练配置区别单列。

## 联邦与能力

- FedAvg Full FT：按可见训练图像数精确加权聚合全部原始参数，广播后P=G。
- FedAvg+LoRA：同样聚合全部A/B，广播后P=G。
- FedSA：仅A按训练图像数聚合；B及AdamW状态保留。P使用广播后A与本地B。
  G/U临时使用可见客户端B的等权平均，不回写私有B；评估上传B的通信独立记录。
- PEGO：按投影/组编号聚合A/B，保留原分组和正则，不平均BA，也不混合专家组；P=G。

G为可见测试集客户端宏平均，P为广播后模型在各自测试集的宏平均，U为留出客户端BACC，
O=(G+P+U)/3。FedSA以P_val选模，其余三种方法以G_val选模。
这是本项目的联邦/任务适配（†）；原方法机制与统一优化配方分别记录。
FedSA的G/U构造沿用项目已声明的评估扩展，不宣称原方法将B作为训练共享因子；
它不平均客户端预测、不使用留出客户端B，且不会覆盖任何客户端B或AdamW状态。

每轮先完成本地训练、共享因子聚合和广播，再进行G_val/P_val验证。
普通LoRA和PEGO广播后P=G；FedSA的P_i使用本轮共享A与本地B_i。
优化器对A/B均使用相同的lr、betas、eps和weight decay，广播后继续各客户端自己的矩和step；
优化器状态不参与聚合。当前轮的训练结束状态、验证选模和成本属于同一个checkpoint。

## 三档学习率与测试边界

每个“方法×骨干×外层折”默认搜索参考LR的1×、0.3×、3×（固定顺序，平局优先1×）。
LoRA对应2e-4、6e-5、6e-4；Full FT对应1e-5、3e-6、3e-5。
其余条件固定，每档最多200轮及相同早停规则；每档只使用可见validation进行训练期评估。
三档全部结束后，以预定G_val/P_val选择配置，再加载其最佳完整checkpoint，**只对胜出配置执行一次最终测试**。
可见test/U从未进入学习率或轮次选择。

默认计划为2骨干×3个LoRA方法×6折=36个折实验，每个内部3档，共108次训练试验。
显式选择`full_lora`时加入全参数基线，得到48折/144次试验。LoRA脚本的`all`等价于`lora`。
`search`报告所有试验的累计轮数、通信、训练/验证耗时及最大显存。
主表另外报告选中轨迹到最佳checkpoint和实际停止的成本。
通信量统计实际共享/私有张量的逻辑字节数，按FP32元素计量；不计公共预训练权重首次分发和传输协议开销。
显存报告客户端训练阶段的PyTorch峰值allocated/reserved，其他客户端的持久AdamW状态存放CPU。

| 骨干 / 方法 | 每客户端每轮训练上传 | 训练下载 | 每轮验证额外上传 | G验证额外下载 |
|---|---:|---:|---:|---:|
| BiomedCLIP / FedAvg+LoRA、PEGO | 7,077,888 B | 7,077,888 B | 0 | 0 |
| BiomedCLIP / FedSA | 3,538,944 B | 3,538,944 B | 3,538,944 B | 3,538,944 B |
| OpenAI CLIP / FedAvg+LoRA、PEGO | 5,898,240 B | 5,898,240 B | 0 | 0 |
| OpenAI CLIP / FedSA | 2,949,120 B | 2,949,120 B | 2,949,120 B | 2,949,120 B |

默认每轮验证一次，因此每折每轮总通信为五个可见客户端上述四列之和。
FedSA的验证下载为临时等权平均B，只供G使用，不覆盖本地私有B或优化器状态；A已在训练广播中同步。
计入每轮G验证后，FedSA在这里不再获得相对FedAvg+LoRA的总参数通信节省；其训练共享范围仍只有A。
FedSA最终测试复用最佳checkpoint中已在该轮验证时收集的B，不重复收费。
最佳轮明确为各方法自身argmax X_val，同时报告实际停止轮；它不表示达到同一性能目标的收敛速度。

为控制全参数checkpoint占用，训练期间最多保留当前最佳、最新断点依赖的最佳版本和last；
搜索结束且最终结果成功保存后，默认仅保留胜出试验完整checkpoint，其他试验的配置、验证记录及成本均保留。
`--keep_all_trial_checkpoints`可保留所有试验权重。此策略只清理当前实验自己生成的文件。

## 本地资产与环境

资源来自[Microsoft官方BiomedCLIP](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224)
及[OpenAI CLIP](https://github.com/openai/CLIP)。医学权重revision为
`9f341de24bfb00180f1b847274256e9b65a3a32e`；其BERT配置revision为
`d673b8835373c6fa116d6d8006b33d48734e305d`。
OpenAI文件SHA256为`5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f`。
文件位于`checkpoints/CLIP/{biomedclip,openai_clip}/`，各自manifest记录所有文件的SHA256。

专用环境`.venv-clip-unified`继承当前PyTorch 2.10.0+cu128，安装OpenCLIP 2.32.0和ftfy 6.3.1；
使用Transformers 4.57.6、timm 1.0.29。每次实验记录实际模型库版本、实现文件SHA256与完整配方。

```bash
# 首次准备；本项目已经完成
python -m venv --system-site-packages .venv-clip-unified
.venv-clip-unified/bin/python -m pip install -r requirements-clip-unified.txt
.venv-clip-unified/bin/python tools/clip/prepare_clip_unified_models.py

source tools/clip/activate_clip_unified_env.sh
# 仅检查正式计划，不启动训练
CLIP_PLAN_ONLY=1 bash run_biomedclip_benchmark.sh 0,1 lora all
CLIP_PLAN_ONLY=1 bash run_openai_clip_benchmark.sh 2,3 lora all
# 执行三种LoRA方法，双骨干六折三档LR
bash run_biomedclip_benchmark.sh 0,1 lora all
bash run_openai_clip_benchmark.sh 2,3 lora all
# 显式加入全参数基线的计划
CLIP_PLAN_ONLY=1 bash run_biomedclip_benchmark.sh 0,1 full_lora all
# 只检查某一骨干
CLIP_PLAN_ONLY=1 bash run_openai_clip_benchmark.sh 0 lora all
# 数据与权重预检
python main_clip.py --alg fedavglora --backbone biomedclip --unseen 0 --validate_only
# 单折完整搜索（实际运行命令）
python main_clip.py --alg fedsalora --backbone openai_clip --unseen 0 --search --resume
```

每个骨干的LoRA计划为18项折实验/54次LR训练，两骨干合计36项/108次。
批量正式运行移除`CLIP_PLAN_ONLY=1`。队列会复制代码快照，每卡串行、任务间按内存余量排队。
默认结果目录为`result/CLIP/<骨干>/<方法>/unseen<编号>_seed0/`，其中包含：
`identity.json`、`validation.jsonl`、`rounds.jsonl`、`best.pth`、`last.pth`、`validation_result.json`。
LoRA额外保存`lora_layout.json`，记录实际注入范围与参数预算。
搜索时各档位于`trials/lr_<倍数>/`，根目录的`result.json`保存胜出配置的G/P/U/O与搜索成本。

```bash
python tools/clip/summarize_clip_unified.py --root result/CLIP
```

汇总只读取已完成的完整数据结果，拒绝混合不同权重、划分、代码或配方。
小样本验证不进入正式主表。此前全参/LoRA检查见[历史双骨干验证](audits/clip_unified_validation_20261023.json)。
本次LoRA专项核验包括因子清单、分组初始化、PEGO值/梯度与重计算、广播和评估不修改客户端优化器状态、
完整checkpoint恢复、通信字节及专用启动器范围；记录见[LoRA框架验证](audits/clip_unified_lora_validation_20261023.json)。
正式训练需使用完整数据与标准200/50/40预算；正确性短测不作为六折性能结果。
