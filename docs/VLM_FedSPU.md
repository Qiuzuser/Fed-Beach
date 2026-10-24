# FedSPU–LLaVA†：Selective个性化微调

入口 `main_vlm.py --alg fedspu_vlm`，协议 `vlm_mistral_selective_fp32_v2`。
支持 LLaVA-Med v1.5-Mistral-7B 与 LLaVA v1.6-Mistral-7B / NeXT，分别执行四源留一。
Selective活动方法仅保留Layer FT、FedSPU、FedAvg＋SPIDER，现已全部接入[三方法统一框架](VLM_UNIFIED_SELECTIVE.md)。
FedSPU的掩码与部分同步规则保留；v1历史产物留在原目录，不能与v2混用。

## 论文及代码依据

- [FedSPU，AAAI 2025](https://ojs.aaai.org/index.php/AAAI/article/view/34172)，使用基础Algorithm 1、公式(3–4)、图2–3。
- [本地正式版PDF](../archive/reference/VLM/thesis/Selective/FedSPU_AAAI2025.pdf)。
- [作者代码](https://github.com/ZiruNiu0/FedSPU)，本地[仓库](../archive/reference/VLM/code/FedSPU)，
  commit `a84aee82a31e9e0e6d6ee28367ef48e550f8801b`；核对CIFAR10的spues.py、spues_client.py、util.py。

原始方法随机冻结神经元，保留完整前向、只优化并通信活动连接；每个服务器坐标只在贡献该坐标的客户端之间加权。
本实现保留这一机制，关闭Algorithm 2客户端退出式ES，所有可见客户端参与，由公共P_val早停控制实验。
按用户指定使用每轮重建的AdamW，替代源码SGD；权重采用实际保留训练QA数，修正参考客户端以len(trainloader)返回batch数的口径。
这是LLM结构、优化配方和评价时序适配，不是作者发布的原生LLaVA实验。

## 原始参数与神经元映射

不增加LoRA、Adapter、可学习Prompt或分类头，不删除神经元，不重新初始化任何原始参数。
冻结CLIP、token embedding、块外最终RMSNorm、lm_head和NeXT image_newline。
32个Mistral Block的q/k/v/o_proj、gate/up/down_proj、两个块内RMSNorm为候选；完整预训练Projector始终训练并共享。
Projector为带原始bias的1024→4096→4096、GELU，加载后验证完整结构。

| 神经元组 | 映射 |
|---|---|
| residual channels R | 一组残差通道索引沿32层共用，以保留残差通道身份 |
| 每Block的head channels D | 从head_dim=128内抽样；相同通道位置用于32个Q头和8个KV头，保留GQA实际输出维度4096/1024 |
| SwiGLU hidden H | 每Block独立抽样；gate/up选同一组hidden，down使用相同输入hidden |
| RMSNorm | 仅R对应的原始weight参与更新；块外最终RMSNorm冻结 |

各Linear只更新输入、输出端点均活动的连接：
Q/K/V为对应head通道×R，O为R×展开后的attention通道，gate/up为H×R，down为R×H。
上述索引只控制参数更新和同步，attention、GQA repeat、SwiGLU及完整网络前向均照常执行。
客户端独立抽样，每轮一次、轮内固定，抽样随机状态随检查点恢复；评价不重采样。

## 预算校准

默认 `--spu_target_fraction 0.0625` 指LLM候选**标量参数**比例2/32，Projector不参与该比例分母。
仅根据参数形状枚举抽样比例的离散变化点，选择最接近目标的活动参数量；距离平局取较小比例。
不使用train/validation/U统计调预算。标准架构得到：

| 项目 | 参数量 |
|---|---:|
| 32个Blocks全部候选 | 6,979,584,000 |
| 两个完整Block的参考预算 | 436,224,000 |
| 校准p | 0.25 |
| 实际活动LLM坐标 | 436,273,152（候选的6.250704%） |
| 完整Projector | 20,979,712 |
| 每轮活动更新量 | **457,252,864，约457.3M** |

RMSNorm按单端点选择，故实际LLM预算比两个Block多49,152个标量，约0.0113%；不宣称严格等参数。
每轮记录活动量、活动比例、神经元比例、mask摘要及各客户端/服务器累计触及量。
Params的百分比以实际完整预训练VLM为分母，保留所要求的M(%)格式。

## 训练、聚合、广播

AdamW：LLM与Projector初始lr均2e-5，betas=(0.9,0.999)、eps=1e-8、wd=0。
每客户端每轮创建新优化器、轮内复用，轮末丢弃moments；累计步数保留。
3% warmup＋cosine覆盖公共最大预算，跨轮不重启；活动LLM和完整Projector的梯度联合裁剪到1.0。
每客户端每轮1个完整epoch，micro-batch2×累积64；按有效答案token总数归一化，保留尾窗口。

原始候选参数主副本、私人历史、活动梯度累积及Adam一二阶矩均FP32，前向/反向使用BF16 autocast，TF32关闭。
损失及归约FP32，仅答案/EOS参与CE，无额外损失。

1. 从客户端当前完整LLM历史与共享Projector开始本地训练。当前活动掩码已于上轮聚合后下发。
2. 只更新活动LLM坐标及全部Projector，上传这些FP32值及神经元索引。
3. 对服务器坐标j计算 `sum(n_i*w_ij)/sum(n_i)`，仅包含选中j的客户端；无贡献的j保持上一轮全局值。
   Projector按全部可见客户端训练QA数做普通FedAvg。
4. 抽取下一轮训练掩码，只将该部分服务器LLM坐标写入客户端历史，并广播完整Projector。
   其余LLM值继续保留客户端历史。
5. 此时评价P；下轮直接使用这套已保存模型/掩码，不再次抽样。

步骤4把原Algorithm 1的下一轮起始部分下载提前到当前轮结束，满足“聚合、广播全部完成后的P”要求。
G/U读取服务器模型；P读取部分广播后的客户端历史＋共享Projector。G评价使用临时模型副本，不回写私人历史。

## 计算、通信和存储成本

实现保留完整网络微分。梯度hook只累积活动坐标的FP32梯度，并及时释放dense叶子梯度；
AdamW在未注册到模型的活动坐标工作区上更新，再写回对应原始坐标。未选坐标从不进入优化器，不受梯度、动量或衰减更新。
不保存7B大小的GPU boolean mask，也不跨轮保存优化器moments；不能据此声称完整反向计算量按p²缩小。

客户端历史存于CPU，聚合逐张量处理，累计触及状态使用bit packing。
**该方法需要较大CPU内存/磁盘**：单客户端全部LLM候选FP32历史约27.92 GB；服务器＋三个客户端约111.67 GB，
另有Projector、活动上传缓存、coverage和checkpoint加载开销。GPU仍承载完整FP32候选参数及工作区，实际峰值必须测量。
效率同时报告活动更新量、梯度候选量、完整私人历史量、单次推理使用的已适配候选量。

训练上下行计入活动LLM＋全部Projector的FP32值和int64索引；不传优化器或原始QA，首次基座部署不计。
G评价需要把客户端尚未同步的全局LLM补集发送给临时副本，**额外下载单列计入总通信**；
已广播的活动部分和Projector不重复收费，私人历史不被覆盖。U由服务器直接评价，不额外下发。
因此必须区分训练部分通信与含G评价的总通信，不用训练稀疏载荷冒充总成本。

## 数据、选模、解码及恢复

沿用[VLM原生公共框架](VLM_UNIFIED_FULL_LORA.md)：SLAKE-EN、VQA-RAD、VQA-Med2019、PathVQA各一客户端，
固定约7∶1∶2清单，逐折排除源/目标重叠，目标库全部合规QA仅用于U。
Med使用RGB、补正方形/336/576视觉token；NeXT保留AnyRes/spatial_unpad。官方归一化一次，无随机在线增强。
官方mistral_instruct与固定中英文简答后缀，展开后4096长度、预留64生成token，超长报错不静默截断。
Greedy、eval、逐条QA、EOS或64新token停止；逐题JSONL保存完整提示、输出、规范化EM、token和停止信息。

G/P先对可见客户端宏平均，U评价整个留出库；报告All/Open/Closed及样本数、O=(G+P+U)/3，最终跨4折平均。
**只按P_val选模、调参和早停**。最大200轮、最少50轮、40次不改善早停；
未舍入严格新高立即保存best，平局较早；0.001只控制stop_ref。last每10轮及结束补存。

检查点保存服务器完整候选、各客户端完整私人LLM历史、共享Projector、当前/上次掩码、抽样RNG、累计步数、
梯度预算/通信/显存/触及统计、全局RNG与选模器。轮末optimizer_states为空符合每轮重建规则。
仅允许完整聚合/广播后的状态；恢复校验FP32/形状/预算、掩码/历史一致性、coverage及通信计数。

## 运行

统一使用两个[固定骨干shell入口](VLM_LAUNCHERS.md)，方法选择为`fedspu_vlm`。
每个骨干默认四折、三档学习率，共12次候选训练；两个模型分别运行并报告。

```bash
# 预览，不训练；可从任意工作目录使用脚本的绝对路径
bash run_llava_med_benchmark.sh 0 fedspu_vlm all --plan_only
bash run_llava_next_benchmark.sh 1 fedspu_vlm all --plan_only

# 正式执行；完整权重及数据准备就绪后使用。重复命令恢复兼容checkpoint。
bash run_llava_med_benchmark.sh 0 fedspu_vlm all
bash run_llava_next_benchmark.sh 1 fedspu_vlm all

# 只运行一个留出折；显式单LR诊断
bash run_llava_med_benchmark.sh 0 fedspu_vlm 0 --single_lr --plan_only
```

`all`作为方法选择时运行全参数与四范式共13方法，每骨干52折实验/156次候选训练。
可以用具体方法名替代范式名；`--seed`、`--assets`、`--data_root`、`--split_dir`、`--output_root`控制公共配置。
默认结果仍为`result/VLM/<范式协议版本>/<骨干>/<方法>/unseen<折>_seed<种子>/`，
各范式目录保留`summary.json/csv/md`；候选LR由可见validation选择，所选状态才运行test/U。
旧分散shell和Python队列已经删除，训练后端保留；源码指纹不一致的旧checkpoint不能强行恢复。
模型资产需完整，小模型功能验证不是完整7B医学问答实验。

