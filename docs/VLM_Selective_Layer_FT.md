# Selective Layer FT-LLaVA†

当前入口为 `main_vlm.py --alg selectivelayer_vlm`，协议 `vlm_mistral_selective_fp32_v2`。
完整结构、数据、优化、评价、成本和运行说明见[VLM Selective统一框架](VLM_UNIFIED_SELECTIVE.md)。

每客户端每轮从32个Mistral Blocks中联合选择2个完整Block，完整Projector始终训练；
冻结CLIP、embedding、块外RMSNorm、lm_head及NeXT image_newline。
先在本地train额外探测1 epoch，不更新权重，逐micro-batch累计平均答案CE梯度平方范数。
服务器求解分数收益减客户端选层不一致惩罚，默认λ=5；budget严格为2。
每个Block仅在选择它的客户端之间按训练QA数加权，Projector在全部可见客户端间FedAvg，
更新并集广播后P=G；G_val选型，U全程隔离。

两组AdamW参考LR均2e-5，betas=(.9,.999)、eps=1e-8、wd=0，每客户端每轮重建；
3% warmup+cosine按累计正式步数推进、clip=1。原始候选持久FP32，BF16 autocast，
FP32累计梯度及状态；micro2×累积64，探测不计作优化step，但计入实际成本。
单轮两个Block+Projector为457,203,712参数，完整候选及跨轮历史另报。

来源：[Exploring Selective Layer Fine-Tuning in Federated Learning](https://arxiv.org/abs/2408.15600)，
[作者代码固定版本](https://github.com/hiyuchang/fed_sel_tune/tree/66f07d374cce65e3ba29bbd460e6b570efe2199f)。
采用发布代码的逐元素二进制平方差目标；论文印出的平方L1形式一般不等价。
保留对源码探测旧梯度累积、本地清梯度时序、按首客户端键聚合和补预算越界的修复。
默认λ=5参考论文Table 4的QA配置；用户指定优化器和预算优先于旧源码默认SGD/lr=.01/单层。

内部兼容模块`util/vlm/legacy.py`仅供历史工具复核，不与当前协议共享结果或checkpoint。
