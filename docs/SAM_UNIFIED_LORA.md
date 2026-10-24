# SAM / MedSAM 统一实验与 LoRA 对照

当前协议：`sam_unified_v1`。统一入口为`run_sam_benchmark.sh`（SAM-B）和
`run_medsam_benchmark.sh`（MedSAM），默认Nuclei七域；用`full_lora`选择全参数基线和三个LoRA方法。
`--recipe legacy`保留旧配方用于历史溯源。
这份协议按用户确认的配置执行，不声称照搬原论文的全部优化器或提示条件。
Prompt的统一配置与入口见 [SAM_UNIFIED_PROMPT.md](SAM_UNIFIED_PROMPT.md)。

## 公共实验设置

| 项目 | 当前设置 |
|---|---|
| 数据 | Nuclei_1024，887张，七域；固定v2清单，训练/验证/测试总数623/89/175 |
| 每折 | 六个可见域使用各自固定train/validation/test；留出域全部图像仅作U |
| 骨干 | SAM ViT-B / 原版MedSAM ViT-B，分别加载各自权重并记录SHA256 |
| 输入/输出 | RGB 1024×1024；细胞核二值标签256×256；H=Conv2d(4,1,1,bias=True)，5个参数 |
| 归一化 | SAM采用官方mean/std；MedSAM逐图min-max；模型内执行一次，原始Nuclei数据不重写 |
| 提示 | 零外部提示，points/boxes/masks=None；保留预训练no_mask_embed与输出tokens |
| 共同冻结 | 原始Prompt Encoder与无分割梯度的IoU预测头 |
| 精度 | 非量化FP32；关闭AMP/TF32；可训练权重及优化器状态为FP32 |
| 分割监督 | BCEWithLogitsLoss(pos_weight=2,reduction='mean')；各方法正则/蒸馏附加，不给蒸馏项套正类权重 |
| 预算 | batch4，每可见客户端每轮1个完整epoch，保留尾批，最多200轮，seed0 |
| 选模 | G/U方法按G_val宏平均；P方法按广播后的P_val宏平均 |
| 停止 | 每轮验证，至少50轮，patience40，min_delta0.001仅控制计数清零 |
| 保存 | 实际选模分数任何严格新高即保存最佳完整状态；平局保留较早轮；每10轮存last，结束补存 |
| 评价 | logit>0；逐图单通道Dice，双空1、单空0；G/P按可见域宏平均，O=(G+P+U)/3 |
| 汇总 | 同一个选定checkpoint的G/P/U/O；七折等权均值及总体标准差；按骨干分别报告 |

数据定义、分组依据及公开协议见 [SAM_NUCLEI.md](SAM_NUCLEI.md)。PanNuke采用图像级随机划分，
其他域保持可核实患者/切片组；七个域不等同于七家医院。

## X 与选模指标的明确定义

新协议中的 `X_val` 是实际选模分数的兼容字段，**不再固定表示G/P平均**。
每条评估记录同时保存 `selection_metric`、`selection_score` 和 `balanced_val`。

| 方法 | 方向 | selection_metric / X_val |
|---|---|---|
| FedAvg Full FT | G | G_val |
| FedAvg+LoRA | G | G_val |
| FedSA-LoRA | P | P_val |
| FedAvg+PEGO | U | G_val |

`balanced_val=(G_val+P_val)/2`只作诊断。保留 `--selection_policy balanced` 作为单独实验协议；
其checkpoint和结果不能与objective策略混用。其他已注册方法通过显式G/P/U映射选择对应指标。

最佳保存：`X_val > best_X`，无四舍五入、无min_delta门槛。
早停参考：仅当 `X_val > stop_ref + 0.001` 更新stop_ref并清零计数；否则计数加一。
计数>=40且已完成>=50轮才停止。最佳checkpoint可以来自第50轮之前。
测试G/P/U/O不参与轮次选择；同一行不拼接各指标的独立最高值。
checkpoint中的方法状态包含该轮共享/私有参数、客户端Adam状态以及FedSA所选头编号；
last另外包含完整最佳状态、早停计数、CPU/CUDA/NumPy/Python随机状态。

## LoRA 共同配置

| 项目 | 配置 |
|---|---|
| 注入 | 编码器12个Blocks的独立Q/V；解码器7处注意力的独立Q/V，共38个投影；K冻结 |
| 原始参数 | 全部冻结；仅LoRA A/B与H训练，不新增LoRA bias |
| Rank | 普通LoRA/FedSA：r=16；PEGO：4组×rank4，总rank16 |
| Scale | 普通LoRA alpha=16，alpha/r=1；PEGO各组scale1，直接相加 |
| 初始化 | A=Kaiming uniform(a=sqrt(5))，B=0；普通LoRA/FedSA共用A初值，PEGO四组按行拼接与之完全一致；H同初值 |
| 参数数 | 每模型684,037＝684,032个LoRA参数＋5个H参数，约原版SAM的0.73% |
| 优化器 | Adam，lr1e-4，betas(0.9,0.999)，eps1e-8，weight_decay0，所有可训练参数同学习率 |
| 生命周期 | 每客户端独立、跨轮保留一阶矩/二阶矩/step；广播后继续使用本地状态，不上传优化器状态 |
| 随机层/日程 | LoRA dropout0；无warmup、学习率调度或梯度裁剪 |
| PEGO目标 | BCE＋1e-3×(Preserve+Diversify)，覆盖全部38个投影，沿用当前官方代码方向的逐元素L1求和 |

为了顺序模拟多个客户端，共用一个GPU模型存储；Adam对象可以在每轮重建，但完整加载该客户端
保存的状态，因而状态在数学上连续。客户端状态独立复制到CPU，避免其他客户端的Adam状态
常驻GPU并影响显存统计。测试与独立持久Adam对象逐步比较更新及状态。

全参数基线训练图像编码器、有效解码器和H，共93,596,645个参数；使用公共BCE，
优化器保留参考配方AdamW(lr1e-4,wd0.01)，每客户端每轮重建，不与LoRA的持久Adam混称。

## 联邦机制

- FedAvg+LoRA：A/B/H按源客户端训练图像数精确加权聚合、广播，P=G。
- FedAvg+PEGO：按相同投影及组编号对A/B/H精确加权聚合、广播，P=G。
- FedSA：仅共享A；B、H及Adam状态留在客户端。P为广播后A＋本地B/H。
- FedSA G/U：在工作模型中临时等权平均可见客户端B，逐一代入未平均的私有H，
  按可见validation宏平均Dice选一个头；同分选择编号较小者，G/U共用该头。
  平均B和所选H不回写客户端私有状态，也不改变客户端Adam状态。
- FedSA构造G/U所需B/H传输单独记录为评估通信；训练载荷只含A。
  每客户端上传本地B/H，下载临时平均B及其余5个候选H；本地H可直接复用。
  选定头复用于G/U，不再次下载，也不覆盖客户端私有状态。

通信统计版本为`sam_distributed_evaluation_comm_v2`：按FP32载荷计训练上传、广播及
分布式G评估所需的额外参数传输。已广播的共享参数不重复计数；FedSPU另计未广播的全局
编码器补集，GA另计每客户端每轮两个FP64反馈分数。初始骨干部署、普通报告指标及检查点I/O不计入。
这是串行模拟器对应的逻辑通信量，不是实测网卡流量。
旧版集中评估的Comm.不可与新口径混合汇总，历史产物不回写。

## 启动和结果

仅打印计划，不运行训练：

```bash
SAM_PLAN_ONLY=1 bash run_sam_benchmark.sh 0,1 full_lora all
SAM_PLAN_ONLY=1 bash run_medsam_benchmark.sh 2,3 full_lora all
# 只运行三种LoRA，排除全参数基线
SAM_PLAN_ONLY=1 bash run_sam_benchmark.sh 0,1 lora all
```

前两条各为单骨干×四种方法×七折＝28项，合计56项；第三条为SAM-B的21项LoRA任务。
正式运行时移除 `SAM_PLAN_ONLY=1`。本次只执行CPU测试与GPU短流程，没有提交正式七折训练。

默认结果：`result/SAM/nuclei_70_10_20/sam_unified_v1/{sam,medsam}/<method>/`。
骨干由脚本名称固定；完整选项见[统一入口](SAM_METHODS.md)。
结构、损失、优化配方、选模策略和权重身份进入指纹及目录保护；不接受旧配方断点续训新协议。
结果和断点额外记录SAM模型、方法、数据及训练实现的源码SHA256；不同实现的结果不混合汇总。
新口径与旧目录身份不匹配时，使用新的`SAM_SAVE_DIR`；旧实验可用其固定代码快照继续。
统一LoRA入口拒绝误传旧SGD/AdamW学习率、dropout或调度参数。

```bash
python tools/sam/summarize_sam.py --dataset nuclei \
  --save_dir result/SAM/nuclei_70_10_20/sam_unified_v1/medsam \
  --title 'MedSAM unified LoRA' --print
```

汇总表标明每行使用G_val或P_val，拒绝混入旧损失/选模策略的数据。

## 验证记录

有针对性的测试覆盖：加权BCE、目标选模、任意严格新高保存、50轮下限、
独立客户端Adam连续性、断点恢复、FedSA私有状态隔离和选头、真实ViT-B参数预算与初始化对齐、56任务计划。
两个真实骨干×三种LoRA均完成两轮GPU短流程，batch4、每集合最多4张；这不代表正式实验成绩。
检查结果归档于 [sam_unified_lora_validation_20261022.json](audits/sam_unified_lora_validation_20261022.json)。

2026-10-24再次复核公共流程和全部四类范式，补齐分布式G评估通信、GA反馈及源码身份。
两个真实骨干共26组CPU前向、七折数据、182项入口计划及193个回归测试项核查记录见
[SAM框架复核](audits/sam_framework_review_20261024/README.md)。本次未启动新的正式训练。
