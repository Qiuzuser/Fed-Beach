# FedDG-GA–Adapter–LLaVA†

算法名 `feddgga_vlm`，入口 `main_vlm.py`，支持原生 LLaVA-Med v1.5-Mistral-7B
和 LLaVA v1.6-Mistral-7B（NeXT）。与 [FedAvg](VLM_UNIFIED_ADAPTER.md)、
[Ditto](VLM_DITTO_ADAPTER.md) 共用 Adapter 初值、插入位置、预训练 Projector 和本地优化配置。

## 结构与训练

冻结 CLIP、Mistral 的全部原始参数、embedding、最终 RMSNorm、lm_head 和 NeXT image_newline。
32 个 Block 各在 FFN down_proj 输出后、外侧残差前插入独立 Adapter：
`u=FFN(RMSNorm(x)); y=x+(u+δ(u))`。
`δ` 为输入 dropout=0.05、无 bias 的 `4096→256→4096`、Tanh、scale=1，无新增 LayerNorm。
两个投影均 Normal(0,0.02)，上投影不置零；完整预训练 `1024→4096→4096` GELU Projector 含 bias 参与训练。
单套可训练参数 **88,088,576**，其中 Adapter 67,108,864、Projector 20,979,712；比例按实际原始模型总参数计算。

BF16 autocast，持久 FP32 参数、梯度累积及 AdamW 一二阶矩，损失 FP32，TF32 关闭。
AdamW：Adapter lr=5e-5、Projector lr=2e-5，betas=(0.9,0.999)、eps=1e-8、wd=0；
客户端独立跨轮保留状态。累计优化步数执行 3% warmup+cosine，全部可训练参数联合裁剪到范数1。
micro-batch=2、累积64，按窗口有效答案 token 数归一化，尾窗口使用实际 token 数；每客户端每轮1个完整 epoch。

## GA 聚合

复现 [发布代码的 accuracy 分支](../archive/reference/VLM/code/Adapter/FedDG-GA/utils/weight_adjust.py)，
commit `8d03a24a2af2155dc0b8978afacfdb659146bf62`。
[作者训练脚本](../archive/reference/VLM/code/Adapter/FedDG-GA/algorithms/fedavg/train_pacs_GA.py)
在本地训练后评估本地模型，聚合广播后评估全局模型，最后更新下一轮权重。

四源留一，每折三个可见客户端，初始 `a_i=1/3`。每轮在客户端 i 的同一份 validation QA 上计算
`b_i=EM(local_i)` 和 `e_i=EM(global_after_broadcast)`，使用 **All Normalized EM**，单位 [0,1]。

```text
g_i = e_i - b_i
d_t = d_0 - (t-1) * d_0 / R      # t 从0开始；默认 d_0=0.2、R=200
q_i = clip(a_i - g_i/max_j(abs(g_j)) * d_t/M, 0, 1)
a_i_next = q_i / sum_j(q_j)       # 正式实验 M=3
```

同一 `a_i` 用于本轮全部 Adapter 与 Projector 张量，不再乘 QA 样本数。
反馈只改变下一轮权重，不重新聚合本轮模型。gap 全零、步长零或裁剪后总和零时保留原权重，避免 NaN。

**论文与代码差异**：[论文](../archive/reference/VLM/thesis/Adapter/FedDG-GA_CVPR2023.pdf)公式(3)
使用均值中心化 gap；发布代码使用未中心化准确率差、最大绝对值归一化、额外 `1/3` 系数，
零基轮次采用 `(t-1)`。本实现采用发布代码，系数写成 `1/M`（正式实验仍为1/3）。
首轮步长保留0.201（R=200），但按公共预算只运行最多200轮，不使用源码 `comm+1` 次循环。
选模使用源客户端宏平均 G_val，不采用原脚本按 GA 权重计算的验证分数；test/U 只在最佳模型确定后评估。

## 评估、恢复和成本

- G/P/U 使用同一广播后的全局模型，**P=G**，无私有参数或推理状态。
  G/P 对可见客户端宏平均，U 使用留出库全部合规 QA，O=(G+P+U)/3。
- 每轮验证 `X=G_val`；未舍入分数严格新高立即保存，平局保留早轮。
  最多200、最少50轮、40次无显著改善早停，0.001仅影响 stop_ref；每10轮及退出保存最新状态。
- 只有可见 validation 进入 GA。本地额外验证逐题 JSONL 保存在
  `predictions/roundNNNN/ga_local_validation/clientN.jsonl`，聚合后反馈复用 G_val。
- `rounds.jsonl` 的 `efficiency.ga_feedback.last_adjustment` 保存本轮权重、两类分数、gap、步长和下一轮权重。
  检查点 `method.ga` 保存完整反馈历史及权重，与优化器、累计计数和 RNG 一起恢复。
  反馈未完成时拒绝保存完整轮状态；恢复校验反馈链、权重及成本一致性。
- 通信包括 FP32 Adapter+Projector 上下行，另计每客户端每轮两个 FP64 分数，正式实验共48 bytes/轮。
  权重在服务器使用，不需额外广播；优化器与原始 QA 不参与通信，原始基座首次部署不计入逐轮通信。
- 单列额外本地验证 QA 数和耗时，显存峰值包含训练和验证；最佳轮、停止轮、学习率搜索成本分别报告。
  本方法增加一次本地验证生成，不承诺与 FedAvg 相同的每轮耗时。

Med 保留 pad/336/576视觉 token；NeXT 保留 AnyRes/spatial_unpad。
官方 mistral_instruct 加固定简答指令，展开长度4096，推理预留64个新 token，超长报错。
Greedy、eval、无采样，只有答案和 EOS 参与 CE，预测保存字段沿用公共框架。

## 运行

统一使用两个[固定骨干shell入口](VLM_LAUNCHERS.md)，方法选择为`feddgga_vlm`。
每个骨干默认四折、三档学习率，共12次候选训练；两个模型分别运行并报告。

```bash
# 预览，不训练；可从任意工作目录使用脚本的绝对路径
bash run_llava_med_benchmark.sh 0 feddgga_vlm all --plan_only
bash run_llava_next_benchmark.sh 1 feddgga_vlm all --plan_only

# 正式执行；完整权重及数据准备就绪后使用。重复命令恢复兼容checkpoint。
bash run_llava_med_benchmark.sh 0 feddgga_vlm all
bash run_llava_next_benchmark.sh 1 feddgga_vlm all

# 只运行一个留出折；显式单LR诊断
bash run_llava_med_benchmark.sh 0 feddgga_vlm 0 --single_lr --plan_only
```

`all`作为方法选择时运行全参数与四范式共13方法，每骨干52折实验/156次候选训练。
可以用具体方法名替代范式名；`--seed`、`--assets`、`--data_root`、`--split_dir`、`--output_root`控制公共配置。
默认结果仍为`result/VLM/<范式协议版本>/<骨干>/<方法>/unseen<折>_seed<种子>/`，
各范式目录保留`summary.json/csv/md`；候选LR由可见validation选择，所选状态才运行test/U。
旧分散shell和Python队列已经删除，训练后端保留；源码指纹不一致的旧checkpoint不能强行恢复。
模型资产需完整，小模型功能验证不是完整7B医学问答实验。
`--ga_step_size`或`VLM_GA_STEP_SIZE`指定GA步长；参考[实现审计](audits/vlm_feddgga_adapter_20261024/README.md)。

