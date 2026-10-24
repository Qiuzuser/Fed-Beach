# FedAvg＋SPIDER‡（VLM）

当前入口为 `main_vlm.py --alg spider_vlm`，协议 `vlm_mistral_selective_fp32_v2`。
完整结构、数据、优化、评价、成本和运行说明见[VLM Selective统一框架](VLM_UNIFIED_SELECTIVE.md)。
这是SPIDER本地机制的联邦适配，保留‡；不把它描述为作者原生联邦算法。

候选为最后两个完整Mistral Blocks（layers[30:32]）及完整预训练Projector，
包括Attention、FFN、块内RMSNorm及Projector原始bias。其他参数冻结，无新增模块。
每个本地优化step：有效答案token平均梯度→联合裁剪1→累计有符号梯度→AdamW→
重要性软掩码→与固定初始预训练锚点混合。
Projector使用同样软掩码及锚点规则，不排除在外。

逐张量重要性采用abs、样本标准化、sigmoid；全零为0，非零常数为0.5避免NaN。
梯度重要性G>I处M=G/(G+I)，其余0；非零均值重缩放后截断至1。
执行 `w=M*w_updated+(1-M)*w0`，w0跨所有轮固定，绝不是当前轮全局模型。
全部候选含回退坐标都按训练QA数稠密FedAvg并广播，P=G，按G_val选模。

原始参数主副本、锚点、梯度和Adam状态均FP32，BF16 autocast计算，不量化，TF32关闭。
LLM和Projector参考LR统一2e-5，3% warmup+cosine按累计正式step推进；
每客户端每轮重建AdamW及有符号梯度累加器，固定锚点和累计调度保留。
候选共457,203,712参数，通信为FP32稠密载荷，不能按非零掩码比例折减；
记录各张量末步掩码、锚点/重要性/梯度和成本及完整原始参数状态。

来源：[Learn from Downstream and Be Yourself in Multimodal Large Language Models Fine-Tuning / SPIDER](https://github.com/WenkeHuang/SPIDER)，
[固定版本训练代码](https://github.com/WenkeHuang/SPIDER/blob/197c93454560095ed357e1ebb318c7b2022921fc/Code/train/SPIDER.py)。
发布代码使用有符号梯度求和，论文描述0.85动量；本实现明确采用前者。
用户统一设置覆盖旧的2e-4/2e-5及linear无warmup。历史配方保存在内部兼容模块`util/vlm/legacy.py`，
不能与当前Med/NeXT四折v2结果混用，也不自动迁移旧checkpoint。
