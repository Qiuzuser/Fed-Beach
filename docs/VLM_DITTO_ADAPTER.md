# Ditto–Adapter–LLaVA†

方法入口 `ditto_vlm`，共用 `main_vlm.py` ，由[两个骨干入口](VLM_LAUNCHERS.md)启动。
LLaVA-Med v1.5-Mistral-7B、LLaVA v1.6-Mistral-7B / NeXT 均支持；两骨干分别训练和汇总。
结构、冻结范围、输入处理与生成规则沿用 [Adapter 公共框架](VLM_UNIFIED_ADAPTER.md)。

## 两条分支

| 分支 | 参数范围 | 每轮开始 | 上传、聚合、广播 | 推理用途 |
|---|---|---|---|---|
| 上传分支 w | 全部32个 Bottleneck Adapter＋完整 Projector | 从轮初全局 w_t 开始 | 按本折排重后训练 QA 数加权聚合、广播 | G、U |
| 私有分支 v_i | 同样的全部 Adapter＋完整 Projector | 延续本客户端上轮 v_i | 本地保留，广播不覆盖 | P |

两条分支初值相同，CPU上的FP32状态存储独立；所有客户端初始化对齐。
单机模拟串行复用一份冻结骨干和一套活动模型张量，加载各分支独立的 FP32 权重与 Adam 状态进行计算。
这避免复制两份7B骨干，同时保留两套独立的可训练状态。

**Projector 的方法例外：**按用户的 Ditto 专门条款，v_i 包含自己的完整 Projector，跨轮保留。
共同设置中的共享 Projector 对应上传分支；P 使用私有 Projector，不拼接广播后的共享 Projector。

## 目标与训练预算

上传分支使用回答及 EOS 的因果 CE。私有分支使用：

```text
L_personal = CE_mean_over_effective_window_answer_tokens(v_i)
           + (lambda / 2) * SUM_p ||v_i[p] - stopgrad(w_t[p])||²
```

求和范围为全部 Adapter 权重以及 Projector 的 weight/bias；不按参数量取均值。
参考点 w_t 是**本轮本地训练前的全局参数**，整个本地轮固定；不换成刚训练的上传分支、
当前私有分支或下一轮的聚合结果。

每客户端每轮先训练上传分支完整1 epoch，再训练私有分支完整1 epoch，共计2次训练QA遍历。
每分支均采用 micro-batch2、累积64，有效batch128；尾批、尾窗口保留。
每次更新先将累积CE梯度除以窗口真实回答token总数，再加入一次 `lambda*(v_i-w_t)`，
对合成梯度统一做范数1.0裁剪，再执行 AdamW。近端项不被token数或micro-batch数额外缩放。

`--ditto_lambda` 默认 **1.0**，是本项目可配置预设，不宣称对医学VQA最优。
设为0时私有分支退化为独立本地训练。λ只允许依据可见validation选择，额外搜索需记录成本。
默认队列仅搜索0.3×、1×、3×学习率，λ在三个候选之间固定。

## 优化器、随机性与恢复

- 两分支均为 AdamW：Adapter lr=5e-5，Projector lr=2e-5，betas=(0.9,0.999)，eps=1e-8，weight_decay=0。
- 每客户端、每分支独立保留一阶矩、二阶矩、step和累计调度进度；广播不清空，也不聚合这些状态。
- 3% warmup＋cosine，跨度为该分支在公共最大轮数内的累计本地优化步数；跨轮不重启。
- 非量化 BF16 autocast，持久参数、累积梯度、Adam moments和近端归约均FP32，TF32关闭。
- 上传分支沿用公共数据顺序和随机流。私有分支采用独立的客户端/折/轮次种子控制shuffle及dropout，完成后恢复上传随机流。
  在配对测试中，额外私有训练及改变λ均不改变上传FedAvg轨迹。最终最优轮和学习率仍可能因P参与选模而不同。
- `best.pth` / `last.pth` 包含共享参数、所有完整私有参数、两套客户端Adam状态、两套步数/样本/token/耗时计数、
  RNG、选择器、来源指纹和分支映射。恢复会核对形状、FP32、优化器参数组、moments、step与预算。
- 只保存完成聚合广播后的状态。私有分支中途失败不会形成可恢复的半轮checkpoint。

`model_structure.json` 的 `parameter_branches` 明确列出共享与私有复制范围。
`trainable_parameters` 描述物理模型的张量布局；两份逻辑参数复制由 `parameter_branches` 和效率统计表达。

## 评估与成本

每轮完成上传聚合广播后，G使用全局w，P使用各客户端保留的v_i；U仅在选定checkpoint后使用全局w。
按可见validation的 **X=P_val** 选模，同一checkpoint报告All/Open/Closed、样本数与G/P/U/O。
普通QA逐条greedy生成64个新token或遇EOS停止；训练dropout关闭。
四源留一、严格最佳保存、min50/max200、patience40、min_delta=.001仅控制早停、每10轮latest等共同规则保持一致。

| 项目 | 标准 Mistral-7B / Projector 配置 |
|---|---:|
| 单分支 Adapter | 67,108,864 |
| 单分支 Projector | 20,979,712 |
| 单分支／推理可训练参数 | 88,088,576，约88.1M(1.16%) |
| 每客户端两分支可训练参数合计 | **176,177,152，约176.2M(2.33%)** |
| 每客户端每轮单向上传/广播参数 | 仅上传分支88,088,576个FP32参数 |

主 `Params` 报两分支总量，另有 `inference_params`、`parameters_per_branch`、共享/私有数量与物理活动张量数量。
`branch_training` 分别记录两分支的优化步、QA数、回答token数、epoch和耗时（含分支状态装载/保存）。
`client_steps`、`client_train_QA`、`client_answer_tokens`、`client_seconds` 为两分支合计，搜索成本使用合计值。
通信仅计上传分支的FP32上传/广播，私有参数无额外评估上传；checkpoint内保存私有状态不代表联邦通信。
GPU峰值包含两分支计算及评估，并包含私有训练使用的轮初FP32参考权重。

## 来源与明确的迁移

- [Ditto，ICML 2021](https://proceedings.mlr.press/v139/li21h.html)，本地 [PDF](../archive/reference/VLM/thesis/Adapter/Ditto_ICML2021.pdf)。
- [作者源码](../archive/reference/VLM/code/Adapter/ditto/flearn/trainers_MTL/ditto.py)，commit `26d9b29a62f3872dcdf071be08e897607c283bb4`。
  源码中的 `grad + lam*(local_models[idx] - global_model)` 与本实现近端梯度一致；PDF、源码SHA256写入contract。

保留原方法的全局锚定目标和长期私有模型。按本次协议将原SGD替换为独立持久AdamW，
采用全体可见客户端参与、QA数加权FedAvg、生成式答案CE，以及每分支一个完整epoch。
本实现按完整分支顺序执行；作者代码按小批次交替。私有中心仍固定为同一个w_t。
不启用作者实验中的攻击、鲁棒聚合或动态逐客户端λ选择。这是标记†的LLaVA迁移实现。

## 使用

统一使用两个[固定骨干shell入口](VLM_LAUNCHERS.md)，方法选择为`ditto_vlm`。
每个骨干默认四折、三档学习率，共12次候选训练；两个模型分别运行并报告。

```bash
# 预览，不训练；可从任意工作目录使用脚本的绝对路径
bash run_llava_med_benchmark.sh 0 ditto_vlm all --plan_only
bash run_llava_next_benchmark.sh 1 ditto_vlm all --plan_only

# 正式执行；完整权重及数据准备就绪后使用。重复命令恢复兼容checkpoint。
bash run_llava_med_benchmark.sh 0 ditto_vlm all
bash run_llava_next_benchmark.sh 1 ditto_vlm all

# 只运行一个留出折；显式单LR诊断
bash run_llava_med_benchmark.sh 0 ditto_vlm 0 --single_lr --plan_only
```

`all`作为方法选择时运行全参数与四范式共13方法，每骨干52折实验/156次候选训练。
可以用具体方法名替代范式名；`--seed`、`--assets`、`--data_root`、`--split_dir`、`--output_root`控制公共配置。
默认结果仍为`result/VLM/<范式协议版本>/<骨干>/<方法>/unseen<折>_seed<种子>/`，
各范式目录保留`summary.json/csv/md`；候选LR由可见validation选择，所选状态才运行test/U。
旧分散shell和Python队列已经删除，训练后端保留；源码指纹不一致的旧checkpoint不能强行恢复。
模型资产需完整，小模型功能验证不是完整7B医学问答实验。
`--ditto_lambda`或`VLM_DITTO_LAMBDA`指定近端系数；两分支机制及验证口径见本页前文。

