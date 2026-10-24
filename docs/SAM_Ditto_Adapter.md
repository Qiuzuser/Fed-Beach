# Ditto–AdapterSAM†

当前Adapter方法为FedAvg–Adapter（G）、Ditto–AdapterSAM†（P）、FedDG-GA–AdapterSAM†（U）。
两种骨干为SAM ViT-B和MedSAM ViT-B，任务仅使用Nuclei_1024的七域固定划分。
`ditto_sam`是将Ditto个性化机制应用于统一SAM瓶颈Adapter的适配，原论文未报告这套SAM/Nuclei实验。

## 依据与实现取舍

- [ICML 2021论文](../archive/reference/SAM/thesis/Adapter/Ditto–AdapterSAM†.pdf)：Algorithm 1、式(2)；个性化梯度为`grad L_seg(v_i) + lambda * (v_i - w_t)`。
- [作者原始实现](../archive/reference/SAM/code/Adapter/Ditto)，commit `26d9b29a62f3872dcdf071be08e897607c283bb4`，`flearn/trainers_MTL/ditto.py`保留平方L2对应的梯度。
- [作者PyTorch实现](../archive/reference/SAM/code/Adapter/Ditto-PyTorch)，commit `88ed4737f25a0444aedba1eb55a17a13bb22d7d2`，用于核对全局/私有分支及客户端状态。该仓库`models/so/erm_cnn_log_reg.py`部分路径使用未平方范数；本实现严格采用用户指定的论文形式，不照搬这处差异。
- 参数`--ditto_lambda`默认1，来自原始仓库`run.sh`等运行脚本的`--lam=1`。它是实验参考值，未经本项目Nuclei调优；仅用当前折可见validation调参，额外搜索单独计费。

## 模型与本地更新

沿用[统一Adapter框架](SAM_UNIFIED_ADAPTER.md)的30个瓶颈模块及5参数输出头H，所有原始骨干参数冻结。
单分支7,299,461个参数；每客户端上传/个性化两分支合计14,598,922。两分支同初值、独立CPU状态；顺序复用一个FP32骨干和GPU参数存储。

每轮以服务器的Adapter＋H参数`w_t`为固定起点/正则中心：

1. 上传分支加载`w_t`，保留该客户端上传分支的Adam矩，用本地完整训练集更新1 epoch，目标为公共`BCEWithLogitsLoss(pos_weight=2,reduction='mean')`。
2. 个性化分支加载该客户端上轮`v_i`，保留独立Adam矩，同样训练1 epoch，目标为`L_seg(v_i) + (lambda/2) * sum((v_i-stopgrad(w_t))**2)`。
3. 正则仅覆盖Adapter及H，不除以参数量；中心不随上传分支更新或服务器聚合改变。两分支的数据顺序由seed/轮/客户端/分支确定。
4. 服务器只聚合上传分支，权重为`n_i / sum(n_j)`，其中n_i为本地训练图像数。广播仅更新共享分支；私有参数与两个分支的Adam矩保持独立。

两个分支均使用Adam(lr=1e-4, betas=(.9,.999), eps=1e-8, wd=0)，无warmup、调度或裁剪。
参数、前后向、损失及优化器矩均FP32，关闭AMP/TF32。每轮实际进行两遍本地训练，单样本尾批保留。
没有公共数据、教师模型、服务器蒸馏或服务器优化器。

## G/P/U、恢复与成本

G/U使用全局Adapter＋H；P使用本轮训练、聚合和广播完成后保留的客户端私有Adapter＋H。
按可见P_val选模，未舍入分数任意严格新高即保存，平局保留较早轮；独立stop_ref仅在超过0.001时更新并清零早停计数。
默认最大200轮、最少50轮、40次验证不改善早停，每轮验证，每10轮/结束保存last。

最佳与最新checkpoint均保存完整可恢复状态：共享/私有参数、参数名及分支映射、两个分支Adam矩/step、
各客户端分支更新步数/样本数/耗时、模型结构和lambda、可见客户端样本数、随机/数据顺序状态、效率及选模/早停状态。
恢复时选择最近的完整best/last；拒绝PerAda、不同lambda、不同客户端、不同结构或缺少分支优化器的状态。

`*_rounds.jsonl`的components记录上传分割损失、私有分割/加权正则/总损失，以及分支步数、样本数和耗时。
`efficiency_at_best`与`efficiency_at_stop`包含`parameter_breakdown`和`branch_training`。
Params主值计两分支，另报单套推理参数；仅共享分支通信，每客户端每方向29,197,844字节。
六个可见客户端每轮总上下行350,374,128字节；不含初始化冻结骨干、通用传输头或集中模拟评估分发。
GPU峰值包含当前客户端实际双分支顺序训练所需状态和激活，其他客户端Adam状态置于CPU。

## 运行

```bash
# 三个Adapter方法、七折；每个骨干21项，只打印计划
SAM_PLAN_ONLY=1 bash run_sam_benchmark.sh 0,1 adapter all
SAM_PLAN_ONLY=1 bash run_medsam_benchmark.sh 2,3 adapter all
# Ditto，两骨干分别七折；执行训练
bash run_sam_benchmark.sh 0,1 ditto_sam all
bash run_medsam_benchmark.sh 2,3 ditto_sam all
# 单折，可配置lambda，自动恢复兼容的完整状态
python main_sam.py --alg ditto_sam --dataset nuclei --backbone sam \
  --ditto_lambda 1 --unseen_client_id 0 --resume
# 批量覆盖lambda
SAM_DITTO_LAMBDA=0.1 SAM_PLAN_ONLY=1 bash run_sam_benchmark.sh 0 ditto_sam all
```

默认输出`result/SAM/nuclei_70_10_20/sam_unified_v1/{sam,medsam}/ditto_sam/`。
本次仅进行正确性验证，未提交正式七折训练；验证记录见[审计](audits/sam_ditto_validation_20261023.json)。
