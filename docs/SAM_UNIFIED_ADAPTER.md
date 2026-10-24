# SAM / MedSAM统一Adapter框架

公共协议`sam_unified_v1`，Adapter版本`sam_adapter_unified_v2_ditto`。
Nuclei_1024七域、887张图像，固定训练/验证/测试623/89/175；SAM ViT-B与MedSAM ViT-B分别运行和汇总。

| 项目 | 统一设置 |
|---|---|
| 方法 | FedAvg–Adapter（G）、Ditto–AdapterSAM†（P）、FedDG-GA–AdapterSAM†（U） |
| 训练范围 | 仅新增Adapter与H=Conv2d(4,1,1,bias=True)，H含5个参数；所有原始骨干参数冻结，保留必要反向传播通路 |
| 瓶颈 | Linear(d,d/4)→GELU→Linear(d/4,d)，两层含bias；编码器768→192→768，解码器256→64→256 |
| 插入 | 编码器12块×2：注意力输出后/外侧残差前，与原MLP并行。解码器2块×3：Token→Image残差后、Token MLP并行、Image→Token残差后，均在对应LayerNorm之前 |
| 数量 | 编码器24＋解码器6＝30个；块外最终注意力不新增。位置间独立，同一位置跨图像/窗口复用 |
| 缩放及初始化 | MLP并行分支scale=.5，其他增量系数1；固定缩放、dropout0，无新增归一化。nn.Linear默认Kaiming/fan-in bias，上投影不置零；三方法、两骨干、各客户端配对初始化 |
| Ditto两分支 | 上传分支每轮从w_t开始；私有分支从上轮v_i继续。初值相同、存储与优化独立 |
| 目标 | 公共BCEWithLogitsLoss(pos_weight=2,mean)；Ditto私有分支加(lambda/2)Σ‖v_i−stopgrad(w_t)‖²，只覆盖Adapter/H，中心固定轮初全局参数；lambda默认1且可配置 |
| 优化 | Adam lr1e-4、betas(.9,.999)、eps1e-8、wd0；所有可训练参数同学习率。每客户端每分支的FP32矩与step跨轮保留，不聚合；无warmup/调度/裁剪 |
| 本地预算 | batch4；FedAvg与GA每轮完整1 epoch；Ditto上传和私有分支各完整1 epoch，分开记录额外训练成本 |
| 聚合 | FedAvg与Ditto按训练图像数加权；Ditto仅聚合上传分支，广播不覆盖私有分支。GA保留原动态权重及可见validation反馈 |
| 数据与精度 | 仅当前Nuclei数据；非量化FP32，关闭AMP/TF32，无公共数据、服务器蒸馏或教师 |
| G/P/U | G/U用服务器全局模型；Ditto的P用本轮训练、聚合与广播后保留的私有模型；FedAvg/GA广播后P=G |
| 选模 | G/U方法选G_val，Ditto选P_val；test/U不参与。每轮验证，最大200、最低50、patience40；严格新高保存，平局较早轮；min_delta=.001只控制早停计数 |
| 参数 | 单套7,100,928＋198,528＋5＝7,299,461（7.79%）；Ditto双分支14,598,922，推理一套；共享、私有、总量和分支成本分别报告 |
| 恢复 | 保存模型结构、Adapter/H、分支映射、各分支参数/Adam/更新计数、随机和数据顺序状态、效率与选模/早停状态；GA另保存聚合权重/反馈。Ditto的完整best和last均可恢复 |

编码器：`a=Attention(LN1(x))`，`y=x+a+δ_attn(a)`，`z=y+MLP(LN2(y))+.5*δ_mlp(LN2(y))`。
公共数据处理和Dice定义见[统一公共协议](SAM_UNIFIED_LORA.md)。
方法依据与边界：[Ditto](SAM_Ditto_Adapter.md)、[Adapter插入布局](SAM_FedAvg_Adapter.md)、[FedDG-GA](SAM_FedDG_GA_Adapter.md)。

通信统计采用`sam_distributed_evaluation_comm_v2`，GA每客户端每轮额外计入两个FP64
验证反馈分数，共16字节上传；已广播的Adapter/H用于后续G评估，不重复下载。
结果固定源码SHA256；跨代码版本或通信口径不混合汇总。未完成七折的均值标记为阶段统计。

```bash
SAM_PLAN_ONLY=1 bash run_sam_benchmark.sh 0,1 adapter all
SAM_PLAN_ONLY=1 bash run_medsam_benchmark.sh 2,3 adapter all
bash run_sam_benchmark.sh 0,1 ditto_sam all
bash run_medsam_benchmark.sh 2,3 ditto_sam all
```

两个入口分别固定骨干；Adapter计划各21项、合计42项，单方法各7项。
`SAM_DITTO_LAMBDA`可覆盖批量Ditto的lambda；只用可见validation调参并另计预算。
新Adapter版本不与旧协议结果混合。验证见[Ditto核查](audits/sam_ditto_validation_20261023.json)。
