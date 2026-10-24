# FedSPU†：CLIP Selective个性化微调

当前入口`main_clip.py --alg fedspu`支持BiomedCLIP和OpenAI CLIP ViT-B/16。
方法保留完整网络前向，每轮随机选择神经元连接，部分聚合/下载，未下载坐标保留各客户端历史。
当前Selective活动矩阵为 **Selective Layer FT† / FedSPU† / FedAvg＋CLIP-AST†**。
原FedSelect已从活动算法、模型类、CLI、启动器和汇总矩阵移除，源码与旧配置归档于
`archive/retired_clip_fedselect_20261023/`；历史结果和参考材料保留。

## 依据与适配范围

- 论文：[FedSPU: Personalized Federated Learning for Resource-Constrained Devices with Stochastic Parameter Update](https://ojs.aaai.org/index.php/AAAI/article/view/34172)，AAAI 2025，Algorithm 1、Eq.(3–4)、Fig.2–3。
- [用户指定PDF](../archive/reference/SAM/thesis/Selective/FedSPU–SAM†.pdf)。
- [作者代码](https://github.com/ZiruNiu0/FedSPU)，本地`archive/reference/SAM/code/Selective/FedSPU/`，commit `a84aee82a31e9e0e6d6ee28367ef48e550f8801b`。
- 重点核对`CIFAR10/spues.py`、`spues_client.py`及`util.py`中的随机神经元选择、局部历史合并、贡献者加权聚合。

原方法使用CNN。这里只把其选择/通信机制映射到预训练CLIP视觉Blocks；不添加LoRA、Adapter、Prompt或分类头。
实现基础FedSPU，不启用Algorithm 2的客户端退出式ES。全部可见客户端参与，使用公共P_val选模/早停。

## CLIP设置

| 项目 | 配置 |
|---|---|
| 骨干 | BiomedCLIP ViT-B/16＋PubMedBERT；OpenAI CLIP ViT-B/16；统一入口固定的各自预训练权重和校验值 |
| 候选范围 | 图像编码器全部12个原始Transformer Blocks；Q/K/V/O、FFN、块内LayerNorm及bias |
| 固定冻结 | 完整文本塔、视觉Patch/CLS/位置嵌入、块外归一化、最终图文投影及logit_scale |
| 分类 | 8类公共医学类别文本，原生tokenizer/池化；冻结文本特征可缓存；归一化图文余弦×原始exp(logit_scale) |
| 损失 | 公共无权重、无label smoothing的平均八类CE；不增加方法正则 |
| 神经元预算 | 所有客户端p=.5；每轮重采样；支持`--spu_neuron_fraction`在(0,1]范围内显式消融 |
| 选择映射 | 整条视觉残差流共用一组活动通道；各Block独立抽取Q/K/V共同通道和FFN隐藏通道；连接两端都活动才更新，bias/LayerNorm跟随对应通道 |
| 前向 | 原生完整图像编码器前向，未选坐标继续参与计算；不删除神经元或缩小张量 |
| 本地优化 | AdamW，参考lr=2e-5，betas=(.9,.999)，eps=1e-4，weight_decay=.01；仅活动原始坐标受到更新/衰减 |
| 优化器生命周期 | 每客户端每通信轮重建，轮内所有batch/epoch复用；轮末丢弃矩；累计优化步计数跨轮保存 |
| 日程 | 按客户端累计步数连续余弦至0，最大周期200轮；无warmup、无裁剪，不随轮次重启 |
| 公共预算 | FP32，关闭AMP/TF32；batch32、每客户端每轮完整1 epoch；保留尾批，包括单样本尾批 |
| 选模/恢复 | P_val；每轮广播后验证；200/50/40预算及独立min_delta规则；完整轮末状态可恢复 |

优化器使用此前确定的CLIP Selective统一配方，区别于论文SGD及发布代码SGD lr=.005。
仅将活动坐标临时打包交给标准AdamW，并把更新写回原始参数；打包向量是优化器工作区，不是新的模型模块。
未选坐标没有优化器矩，不受weight decay影响；此处不能用“把梯度乘0后对整张量AdamW.step”替代。
候选张量仍执行密集反向传播，因此不声称计算量按活动比例同比下降。

## 联邦流程与P定义

每个客户端保存完整视觉候选参数历史。初始状态来自同一预训练权重。
本轮使用上轮结束时已经部分下载好的模型和掩码训练；只上传活动坐标及对应神经元索引。
服务器逐坐标按训练图像数加权，只对上传该坐标的客户端归一化；无贡献者的坐标保持上轮全局值。
不上传完整客户端历史，也不把私有历史额外平均成G模型。

聚合后为每个客户端抽取下一轮掩码，立即将对应全局坐标写入其本地历史，其他坐标不变。
这等价于把原算法下一轮训练前的部分下载提前到本轮末，不增加一次下载；P评估使用这一已广播的模型。
下一轮复用保存的掩码，不再次采样；评估也不改变掩码或采样RNG。

- G/U：当前服务器模型，U不参与选择、训练或超参数搜索。
- P：广播后完整客户端模型，其中未下载坐标保留本地历史。
- p=1时，所有候选坐标都同步，退化为该候选范围上的FedAvg，P=G。

原demo的Flower消息还把完整personal model放入metrics。本项目按论文Algorithm 1的局部持有/部分传输协议模拟，
不把中央模拟器内的客户端CPU存储描述为额外网络上传。
发布代码`num_examples`使用batch数；这里按公共协议改为训练图像数，避免尾批导致权重偏差。

## 参数、通信和辅助状态

两个ViT-B视觉Blocks的参数数一致：

| 项目 | 默认p=.5 |
|---|---:|
| 候选原始参数 | 85,054,464 |
| 每轮实际更新参数 | 21,293,568 |
| 活动标量占候选比例 | 约25.04% |
| 每轮保留的非活动历史坐标 | 63,760,896 |
| 每方向神经元索引 | 187,392字节，int64 |
| 每客户端每轮每方向 | 85,361,664字节，活动FP32值＋索引 |

**p=.5是神经元比例，不是更新50%的权重。** 大矩阵的活动连接数约为p²。
Params主值报告实际活动参数；同时报告梯度候选参数、完整客户端历史、平均/最大活动量及累计更新并集。
所有活动坐标本轮都上传，故本轮“私有活动参数”为0；个性化来源是非活动历史，而非一套固定私有模块。
不能把完整历史85M与活动21M相加成为新的模型容量。

通信是逻辑FP32值和紧凑int64索引的估算，上下行均计；不计初始预训练骨干分发和通用传输头。
每轮掩码由索引重建，不把完整bool掩码当作通信载荷。
CPU端保存历史和累计访问bool掩码，相关大小单列；GPU峰值包含完整前后向、活动坐标工作区和当轮AdamW矩。

`selection.jsonl`记录本轮训练掩码摘要、下轮掩码摘要、服务器覆盖量和部分广播时机；
`rounds.jsonl`记录每客户端实际更新步数/样本数/学习率/活动量。
Checkpoint保存服务器和各客户端历史、当前/上轮掩码、独立采样RNG、累计并集、调度步数及选模/早停状态。
只在完整轮末保存；此时原定下一轮会重建优化器，因而不保存已结束轮的AdamW矩，恢复时仍严格复现连续运行。

## 使用和当前接入状态

```bash
source tools/clip/activate_clip_unified_env.sh
# 仅检查两个骨干×六折的12个任务、三档学习率共36次试验
CLIP_PLAN_ONLY=1 bash run_biomedclip_benchmark.sh 0 fedspu all
CLIP_PLAN_ONLY=1 bash run_openai_clip_benchmark.sh 1 fedspu all
# 单折运行示例
python main_clip.py --alg fedspu --backbone biomedclip --unseen 0 --search --resume
```

结果：`result/CLIP/{biomedclip,openai_clip}/fedspu/unseenN_seed0/`。
三档参考LR为2e-5、6e-6、6e-5；仅根据源validation P_val选择，选定后测试一次G/P/U/O。

三种方法均已完成[Selective双骨干统一接入](CLIP_UNIFIED_SELECTIVE.md)。当前统一模型将Q/K/V拆成独立原始张量，
每Block按16个张量计数，FedSPU端点掩码、活动标量总数和部分下载规则保持一致。旧四数据集启动器的P槽位也已替换为FedSPU，
其冻结文本分类兼容入口同样使用上述选择、部分广播与AdamW配方；正式ISIC统一评估使用`main_clip.py`。

验证包括发布聚合函数数值对照、严格冻结、p=1退化、私人历史保留、独立mask RNG、AdamW轮次重建、
恢复与连续运行一致、两个原生模型参数范围，以及实际GPU短程/批次检查。
未提交正式六折训练；验证记录见[审计](audits/clip_fedspu_validation_20261023.json)。
