# VLM Selective 统一框架

当前协议为 `vlm_mistral_selective_fp32_v2`，入口 `main_vlm.py`。
三种方法均支持独立运行 LLaVA-Med v1.5-Mistral-7B 和 LLaVA-NeXT v1.6-Mistral-7B。
内部兼容模块 `util/vlm/legacy.py` 的历史 Layer FT/SPIDER 配方仅用于历史复现，不能混入 v2 汇总或恢复。
FedSPU v1 的掩码、部分同步和个人历史机制保留；v2 统一入口、依赖和指纹，旧结果仍保留在旧目录。

| 角色 | 方法／CLI | 选择与更新 | 聚合、广播与评价 | 选模 |
|---|---|---|---|---|
| G | Selective Layer FT-LLaVA† / `selectivelayer_vlm` | 每客户端每轮训练集梯度探测，服务器联合选择2个完整Block；Projector始终完整训练 | 每个Block仅在选中客户端间按训练QA数加权，Projector全源FedAvg，更新层并集广播；P=G | G_val |
| P | FedSPU-LLaVA† / `fedspu_vlm` | 32个Blocks随机活动神经元及关联原始参数，每轮重采样、轮内固定；完整Projector | LLM坐标仅按活动贡献客户端QA数加权；未覆盖服务器坐标保留；部分广播，未同步客户端历史保留；G/U服务器、P个人历史+共享Projector | P_val |
| U | FedAvg＋SPIDER‡ / `spider_vlm` | 最后两个Blocks（30/31）及Projector，重要性软掩码，每次Adam更新后与固定预训练锚点混合 | 所有候选坐标按训练QA数稠密FedAvg，包括回退坐标；全部候选广播；P=G | G_val |

## 共同结构与数值规则

仅更新预训练原始参数；不添加LoRA、Adapter、Prompt、分类头，不物理裁剪网络。
冻结CLIP Vision Encoder、token embedding、块外最终RMSNorm、lm_head、NeXT image_newline。
候选Block含Q/K/V/O、SwiGLU gate/up/down和两个块内RMSNorm；验证Mistral GQA实际维度。
保留预训练Projector的1024→4096→4096、GELU及两层bias，不重新初始化。

训练候选及其持久主副本、全局历史、FedSPU客户端历史和SPIDER锚点均为FP32。
未成为候选的冻结权重可BF16存储，运算使用BF16 autocast，完全不量化；TF32关闭。
Layer FT跨轮可能再次选择任意Block，因此全部32个候选Block的主参数始终FP32，冻结时也不降精度。
CLIP可无梯度提取特征，冻结LLM仍保留到Projector和选中参数的梯度通路；训练dropout关闭。
激活检查点可用，训练、验证及生成都经过相同原始网络。

每客户端每轮新建AdamW，betas=(0.9,0.999)、eps=1e-8、weight_decay=0；
LLM和Projector参考学习率均为2e-5，统一3% warmup+cosine，全部活动梯度联合裁剪1.0。
调度按客户端累计正式优化步推进，跨度为`rounds × ceil(retained_train_QA/128)`；
重建优化器不重启调度，探测不推进步数。首个warmup更新的LR为0，沿用所有VLM统一范式的日程函数。
每轮1个完整本地epoch，micro-batch=2、累积64；保留尾批/尾窗口。
只监督答案及EOS，其他标签为−100；FP32 CE求和，梯度按当前累积窗口真实有效答案token总数归一化。
活动梯度通过叶参数hook收集到FP32工作区；未选参数不进入AdamW，也不受动量或衰减更新。
`--optimizer_device cpu` 可把工作区和状态放CPU；默认与模型同设备，选择写入协议。

## 方法规则及参考差异

Layer FT探测额外遍历一遍本地训练集：每个micro-batch计算独立的平均答案token CE梯度，
按Block累计各参数梯度平方和，FP32归约；不更新权重。仅保存逐层分数并及时释放稠密梯度。
使用独立训练loader，恢复探测前RNG，随后执行正式训练epoch。
联合目标沿用[作者固定版本代码](https://github.com/hiyuchang/fed_sel_tune/tree/66f07d374cce65e3ba29bbd460e6b570efe2199f)：
`max Σ score[i,l] x[i,l] − λ Σ_{i<j,l}(x[i,l]−x[j,l])²`，每客户端预算2层。
SciPy/HiGHS MILP求解二进制选择，FP32分数转double仅用于求解器；预算不足时按本地分数补齐到2层。
默认`--sel_balance 5`依据[论文Table 4的QA设置](https://arxiv.org/html/2408.15600v1#S0.T4)，
这是未指定系数的实现选择，写入配方；0仅用于显式关闭联合惩罚的消融。
保留已有实现对源码累积旧梯度、训练前清梯度、首客户端键集合聚合及补预算越界的修复。
使用用户要求的AdamW及共同调度，替换旧SGD/lr=.01/单Block设置。

FedSPU不启用客户端退出式ES。默认`--spu_target_fraction 0.0625`为LLM标量预算，
仅依据结构校准神经元比例，Mistral-7B得到p=0.25；不使用U或validation校准。
残差通道、GQA head通道及SwiGLU成对hidden神经元按固定映射控制原始连接更新。
每轮聚合末尾抽取下一轮掩码并只下发该子集，P验证在此次部分广播后进行；评价不再次抽样。
G临时装载完整服务器模型，额外下载未同步的LLM补集，不改写私有历史。
完整神经元映射及源码依据见[FedSPU说明](VLM_FedSPU.md)。

SPIDER按[作者固定版本代码](https://github.com/WenkeHuang/SPIDER/blob/197c93454560095ed357e1ebb318c7b2022921fc/Code/train/SPIDER.py)
累计**有符号、经token归一化及联合裁剪的梯度**；每客户端每轮清零累加器，与AdamW一起重建。
逐张量以`sigmoid(zscore(abs(value)))`计算锚点与梯度重要性，样本标准差；全零输入为0，非零常数为0.5避免NaN。
梯度重要性G严格大于锚点重要性I时置`M=G/(G+I)`，否则0；除以非零位置均值并截断至1。
每个优化step执行`w ← M*w_updated +(1-M)*w0`，包括完整Projector。
w0始终为初始预训练FP32权重，不能换为当前轮全局权重。
论文描述0.85梯度动量，发布代码使用有符号求和；本实现明确沿用后者。
共同2e-5/3% warmup+cosine覆盖旧2e-4/2e-5、linear无warmup设置。

## 数据、评价与完整恢复

固定四源SLAKE-EN、VQA-RAD、VQA-Med 2019、PathVQA，按已审计图像/病例分组约7:1:2清单，逐折排除跨源重叠。
每折三个可见客户端，留出库全部合规QA只用于最终U。Layer FT探测只读取可见train；测试和U不参与选层、调参或选模。
沿用各自官方视觉处理：Med pad后336、576 token；NeXT AnyRes/spatial_unpad并记录实际token数。
官方mistral_instruct及英文/中文固定短答指令，完整视觉、文本、答案与EOS展开后计数4096；
推理预留64，超长直接报错，不静默截断视觉序列。
生成eval、greedy、num_beams=1、单答案、max_new_tokens=64，遇EOS停止，不采样或附加重复限制。
Normalized EM报告All/Open/Closed及样本数；G/P为可见客户端宏平均，U为留出全库，O=(G+P+U)/3。
每个问题保存完整提示、输出、规范化答案、EM、token IDs/数量、停止原因及模型/折/轮/checkpoint身份。

最多200轮，最少50轮；每轮聚合广播完成后验证，40次无足够改善早停。
原始未舍入X_val严格大于best_X立即保存完整最佳状态，平局保留早轮；
只有`X_val > stop_ref + 0.001`才更新stop_ref并清零计数。
每10轮、结束/早停补存last；最终从同一个best状态评价G/P/U，分别报告best round与stop round。

完整轮检查点包括全部候选历史、Layer FT选择/评分、FedSPU个人历史/掩码/RNG/覆盖集合、
SPIDER不可变锚点、累计正式步数、探测/时间/通信/内存计数及公共选择器、随机状态。
轮边界不保留已经按规则丢弃的Adam状态。部分probe或局部更新不能作为完整checkpoint；
恢复先校验配方、客户端、原始参数布局、dtype、锚点及日程，再装载状态。
权重、tokenizer、处理器、官方代码版本与本地实现均校验/记录指纹。

## 参数与成本

| 量 | Layer FT | FedSPU（默认校准） | SPIDER |
|---|---:|---:|---:|
| 每轮LLM更新/候选标量 | 436,224,000 | 436,273,152 | 436,224,000 |
| Projector | 20,979,712 | 20,979,712 | 20,979,712 |
| 每轮总量 | 457,203,712 | 457,252,864 | 457,203,712 |
| 选择成本 | 每轮额外完整train梯度探测，32层 | 结构校准及随机端点选择 | 每步重要性/掩码/锚点运算 |

Params格式为`457.2M(实际完整模型百分比)`；实际运行按参数计数，不硬编码分母。
分别记录每轮活动量、累计触及量和完整候选/推理历史量；FedSPU预算略多来自RMSNorm单端点，不能称严格等参数。
Layer FT的额外探测QA/批数/耗时单列并计入client_seconds，搜索总成本包含它。
SPIDER记录每张量末步非零掩码量及均值、锚点/重要性/梯度和内存，不用稀疏掩码比例替代训练预算。
没有额外教师，teacher成本为0。

通信以FP32载荷计数：Layer FT选中权重上传、更新并集下发，附加每源32个FP32分数和2个int64层索引；
FedSPU活动坐标+Projector+int64端点索引，并单列G额外补集下载；SPIDER全部候选稠密上传/下发。
排除初始预训练分发、JSON/协议封装开销，最佳轮与实际停止轮分别记录总量。
GPU峰值含探测、本地训练及评价；记录allocated/reserved。CPU历史与优化工作区也在方法诊断中说明，
不把活动参数比例等同于前向算力、完整模型显存或部署需求。

## 运行

统一使用两个[固定骨干shell入口](VLM_LAUNCHERS.md)，方法选择为`selective`。
每个骨干默认四折、三档学习率，共36次候选训练；两个模型分别运行并报告。

```bash
# 预览，不训练；可从任意工作目录使用脚本的绝对路径
bash run_llava_med_benchmark.sh 0 selective all --plan_only
bash run_llava_next_benchmark.sh 1 selective all --plan_only

# 正式执行；完整权重及数据准备就绪后使用。重复命令恢复兼容checkpoint。
bash run_llava_med_benchmark.sh 0 selective all
bash run_llava_next_benchmark.sh 1 selective all

# 只运行一个留出折；显式单LR诊断
bash run_llava_med_benchmark.sh 0 selective 0 --single_lr --plan_only
```

`all`作为方法选择时运行全参数与四范式共13方法，每骨干52折实验/156次候选训练。
可以用具体方法名替代范式名；`--seed`、`--assets`、`--data_root`、`--split_dir`、`--output_root`控制公共配置。
默认结果仍为`result/VLM/<范式协议版本>/<骨干>/<方法>/unseen<折>_seed<种子>/`，
各范式目录保留`summary.json/csv/md`；候选LR由可见validation选择，所选状态才运行test/U。
旧分散shell和Python队列已经删除，训练后端保留；源码指纹不一致的旧checkpoint不能强行恢复。
模型资产需完整，小模型功能验证不是完整7B医学问答实验。
实现验证见[Selective审计](audits/vlm_selective_framework_20261024/README.md)。

