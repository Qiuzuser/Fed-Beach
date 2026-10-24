# CLIP Selective统一实验框架

`main_clip.py`现已在BiomedCLIP ViT-B/16＋PubMedBERT和OpenAI CLIP ViT-B/16上实现以下三种方法。
本文件描述当前ISIC六客户端统一配方；旧`main_leave_one_out.py`的双塔AST、SGD选层及BF16结果属于历史配方。

| 范式位置 | 方法 / CLI | 选择与更新 | 选模指标 |
|---|---|---|---|
| G | Selective Layer FT† / `lastkblocks` | 每客户端每轮重新选择1个完整视觉Block；λ=10 | G_val |
| P | FedSPU† / `fedspu` | 每轮随机选择p=.5的神经元端点，保留未下载坐标的客户端历史 | P_val |
| U | FedAvg＋CLIP-AST† / `clipast` | 每个视觉Block固定选择6/16个张量；额外1 epoch估计选择统计 | G_val |

## 公共模型与训练约定

- 唯一候选空间为视觉编码器全部12个原始Transformer Blocks：Q/K/V/O、FFN及块内两组LayerNorm的weight/bias，每Block共16个张量，共192个。Q/K/V各自独立，融合权重通过拼接参数表示拆分，保持预训练数值、参数总量和原生Attention流程。
- 完整文本塔、视觉Patch/CLS/位置嵌入、块外归一化、图文投影和预训练logit_scale冻结。没有新增LoRA、Adapter、Prompt或分类头。两种骨干视觉候选参数均为85,054,464。
- 非量化FP32参数、前向、反向和优化器矩；关闭AMP和TF32。完整视觉前向与冻结层梯度通路保留。骨干保持eval以关闭Dropout；eval不等于no_grad。
- 固定八类MEL/NV/BCC/AK/BKL/DF/VASC/SCC完整英文名称，固定文本`This is a dermoscopic image of {class_name}.`；原生tokenizer、256/77长度、掩码、池化和投影。冻结文本特征缓存并随checkpoint保存。
- 图文特征L2归一化，以`exp(pretrained_logit_scale) * image @ text.T`产生八类原始logits。公共CE为无权重、无label smoothing、mean；不先softmax。
- RGB整图直接双三次缩放至224×224、antialias，无裁剪；训练独立水平/垂直翻转p=.5、±15°双线性旋转、RGB填充(123,117,104)、亮度/对比度[.9,1.1]。按公共mean/std归一化一次。验证与测试仅缩放、归一化。
- 每客户端每轮完整1 epoch，batch32，自然类别分布打乱采样，保留尾批；这三种方法不使用batch图文对比损失，单样本尾批有效。

AdamW统一采用参考lr=2e-5、betas=(.9,.999)、eps=1e-4、weight_decay=.01。选中weight、bias、norm使用相同配方。
每客户端每通信轮重建优化器，轮内复用，轮末丢弃一、二阶矩。正式训练按客户端累计优化步数连续余弦至0，
跨度为`最大轮数 × 本地epoch数 × ceil(本地训练样本数/32)`；无warmup、裁剪或跨轮日程重启。
探测不增加正式步数，AST选择训练使用独立日程。固定最大预算的日程不因早停而重新缩放。

## 方法机制与联邦聚合

**Selective Layer FT。** 每轮所有可见客户端从当前全局模型开始，额外完整遍历一次本地训练集，逐batch独立反向，
累加每Block梯度平方和；不执行任何参数更新。服务器使用已有`util/common/layer_selection.py`的联合二进制目标：
`max Σ score[i,k]x[i,k] − 10Σ(i<j,k)(x[i,k]−x[j,k])²`，每客户端预算1个Block。
采用SciPy/HiGHS的MILP求解，预算未满时按局部分数补齐至1；求解失败报错。
这是[发布代码的目标](https://github.com/hiyuchang/fed_sel_tune/blob/master/src/helpers/util.py)，
不将论文P1排版中的范数平方与它混为一谈。
随后仅选中Block进行正式AdamW训练。每个Block只对选择它的客户端按训练图像数重新归一化聚合；
无贡献者的Block保留服务器历史。将更新Block的并集广播给全部可见客户端，故广播后的P=G。
`lastkblocks`为兼容方法标识，不表示固定训练最后一层。

**FedSPU。** 使用基础版本，无客户端退出ES。残差通道在视觉流中共用选择，每个Block独立抽取Attention和FFN隐藏通道；
连接两端均活动才更新，bias/norm跟随相应端点。p=.5时活动原始标量为21,293,568，约占候选25.04%，不是50%。
临时打包活动坐标交给AdamW，再写回原始张量；未选坐标不受梯度更新、动量或weight decay影响。
按坐标在活动贡献者之间以训练图像数加权，无贡献者的服务器坐标保留历史。
各客户端保留完整候选历史；聚合后抽取下一轮掩码并立即完成部分下载，之后评估P，下一轮复用该掩码。
此操作将原算法下一轮训练前的下载提前到本轮末，不增加一次下载。G/U只使用服务器模型。
详细映射、原方法差异和通信口径见[FedSPU说明](CLIP_FedSPU.md)。

**CLIP-AST。** 每个可见客户端从同一预训练初始化出发，对所有视觉候选额外训练1 epoch；独立AdamW与1 epoch余弦日程。
每张量分数为`mean(1/(sqrt(exp_avg_sq)+1e-4))`，不做二阶矩偏差校正。
服务器按本地训练图像数平均客户端分数，然后每Block选最高6个张量；同分使用固定候选顺序稳定排序取末6个，
遵循[发布代码](https://github.com/uyzhang/CLIP-AST/blob/main/main.py)的排序规则。
恢复全部预训练候选权重，丢弃选择阶段优化器，正式训练步数仍为0；随后所有客户端使用同一选择集合，按样本数FedAvg，广播后P=G。

AST在选择阶段和正式阶段均使用`CE + L1(image, pretrained_image) + KL(teacher||student)/(B×8)`。
L1针对L2归一化图像特征取元素均值；KL先求和再除以B×8，两个系数均1。
教师是初始化时复制的冻结视觉塔，eval/no_grad/FP32；文本共享同一冻结缓存，文本一致性项恒为0。
当前AST采用公共预训练温度和视觉单侧范围；旧版双塔AST的固定100尺度、文本训练及跨轮持久AdamW不适用于这组实验。
†表明这些是受公共协议约束的迁移，不能称为未修改的原论文配置。

## 选模、恢复和结果

保留六个来源客户端编号；每折训练五个可见客户端，剩余客户端只用于U报告。每轮聚合和广播后验证：
G_val为服务器模型在五个可见验证集的BACC等权平均，P_val为广播后各客户端模型在本地验证集的BACC等权平均。
G/U方法按G_val选模，P方法按P_val选模。未四舍五入的分数任何严格新高都保存最佳完整可恢复状态，平局保留较早轮。
早停独立维护stop_ref，仅当`X_val > stop_ref + .001`时更新参考值并清零计数；否则计数增加。
最大200轮、最少50轮、40次验证不改善早停；最新checkpoint每10轮、结束或早停补存。

每个“方法×底座×外层折”默认搜索2e-5的0.3×/1×/3×，其余设置固定；只用当前折的可见validation选择。
完整状态包括服务器候选、方法选择集合、FedSPU客户端历史/掩码/RNG、累计触及集合、优化步数、固定文本、
选模/早停、效率统计、数据顺序/增强状态，以及固定骨干资产与源码指纹。
轮末已丢弃的优化器矩不保存；下一轮按规定重建。AST恢复时复用选中集合，不重新选择。
固定不可训练骨干与教师由校验锁定的本地资产重建，checkpoint保存其身份，不复制整个冻结权重文件。

选定最佳checkpoint和学习率后测试一次：G为全局模型在可见测试集的等权平均；P为广播后客户端模型在本地测试集的等权平均；
U为全局模型在留出客户端train/validation/test全部数据上的BACC；O=(G+P+U)/3。
BACC对该评估集真实存在类别计算macro recall，预测候选始终是完整八类。六折分别得到的G/P/U/O再等权平均。
可见test和U不参与训练、选参、早停或LR搜索。

## 成本与产物

- `rounds.jsonl`记录每轮实际本地样本、更新步数、损失、首尾LR和活动参数数；`selection.jsonl`记录Layer FT的梯度分数/选层/并集、AST完整选择阶段或FedSPU掩码摘要。
- `validation.jsonl`记录每轮未舍入G_val/P_val与选模/早停计数；`best.pth`和`last.pth`分别指向/保存最佳与最新完整状态。
- `result.json`同时报告最佳轮、实际停止轮，两个时间点的成本，以及同一最佳轮的G/P/U/O。最佳轮是各方法自身`argmax X_val`，不等于同一性能目标下的收敛速度。
- Params分母为完整原生CLIP双塔。Layer FT每客户端每轮7,087,872个原始参数；FedSPU默认21,293,568；AST按该折实际选中张量大小计算。跨折不同则报告均值±标准差。
- `parameter_activity`同时报告每轮实际更新量、每客户端平均/最大更新量、客户端及全局累计触及量，Layer FT探测样本/批次/时间、AST选择阶段候选量/优化步数/时间、教师参数量和前向样本数。活动量不同，不将三种方法称为等参数量比较。
- 通信为逻辑FP32参数和int64索引payload，上下行均计。Layer FT每轮额外上传12个FP32分数，下发本地选层和更新并集索引；AST首轮额外计每客户端192个FP32分数和72个int64索引，此后只通信共同选中张量；FedSPU训练计活动坐标和神经元索引，每轮G验证另计广播掩码以外的服务器参数下载，临时补齐全局模型，保留P的客户端历史。掩码已知，不重复传索引。初始化骨干分发、最佳checkpoint的离线测试重放和通用传输头不计，不声称实测网络流量。
- GPU峰值覆盖探测、AST选择/教师和正式训练，记录allocated/reserved；无GPU时不会把CPU结果标为GPU成本。额外阶段耗时并入总训练耗时，选择通信并入总通信；AST标注“1次选择阶段＋R轮正式通信”。三档搜索总成本另列于`search`。

## 使用

```bash
source tools/clip/activate_clip_unified_env.sh

# 两入口各18个折实验/54次LR训练，合计36/108；只打印计划
CLIP_PLAN_ONLY=1 bash run_biomedclip_benchmark.sh 0,1 selective all
CLIP_PLAN_ONLY=1 bash run_openai_clip_benchmark.sh 2,3 selective all

# 正式执行；支持中断后恢复
bash run_biomedclip_benchmark.sh 0,1 selective all
bash run_openai_clip_benchmark.sh 2,3 selective all

# 仅BiomedCLIP的AST六折
bash run_biomedclip_benchmark.sh 0 clipast all

# 单方法单折 / 仅检查固定资产和数据
python main_clip.py --alg lastkblocks --backbone biomedclip --unseen 0 --search --resume
python main_clip.py --alg clipast --backbone openai_clip --unseen 0 --validate_only --device cpu

python tools/clip/summarize_clip_unified.py --root result/CLIP
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m unittest tests.test_clip_unified_selective -v
```

默认输出`result/CLIP/{backbone}/{method}/unseenN_seed0/`；源码、协议或QKV表示变化时旧指纹不能续训，使用新输出目录。
`CLIP_UNIFIED_SAVE_DIR`、`CLIP_UNIFIED_DATA_ROOT`、`CLIP_UNIFIED_ASSETS`和`CLIP_UNIFIED_PYTHON`可覆盖路径。
选择求解器需要SciPy≥1.9；测试环境SciPy为1.16.3。
当前验证记录见[审计](audits/clip_unified_selective_validation_20261023.json)，小规模正确性检查不构成正式六折性能结果。
