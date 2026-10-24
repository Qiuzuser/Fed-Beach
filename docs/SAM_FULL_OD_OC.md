# SAM统一标签任务：完整视盘OD与视杯OC

标签协议：`fundus_full_od_oc_v1`。本项目所有SAM方法在训练、验证、可见客户端测试和未见客户端U评价中，共用完整OD与OC两个可重叠的二值目标。通道顺序固定为`[OD, OC]`，标签满足`OC ⊆ OD`。

| 像素区域 | OD目标 | OC目标 |
|---|---:|---:|
| 视盘外背景 | 0 | 0 |
| 盘缘 | 1 | 0 |
| 视杯 | 1 | 1 |

## 实现

当前共享源文件`label_npy/*.npy`存储两个互斥通道：第0通道为盘缘、第1通道为视杯。公共加载器`datautil/fundus_sam.py`调用`datautil/fundus_labels.py`，转换为：

```python
oc = stored_label[..., 1] > 0
od = (stored_label[..., 0] > 0) | oc
target = np.stack([od, oc], axis=-1).astype(np.float32)
```

输出给模型的是`float32 [2,256,256]`标签。逻辑并集保持0/1，并且对已包含视杯的OD标签重复执行也不会改变结果。输入必须是HxWx2二值数组；原版REFUGE的0/128/255标注和本地单通道0/1/2标注不能直接传入该函数。

源图像、源标签和已锁定的7∶1∶2成员清单都保持原文件内容；转换在读取时执行，不影响其他项目对共享源文件的使用。原划分统计使用的杯面积/两通道并集面积，与本任务的杯面积/完整OD面积一致。

所有方法继续使用各自原有的二值分割损失及方法特有目标，不改成互斥类别的softmax/argmax监督。Dice分别评价完整OD和OC，二值化仍为`logit > 0`。指标不把预测OC并入预测OD，也不对预测强制执行包含关系；本次改变的是监督标签语义。

G1020的229张空OC保持全0，OD按并集规则计算；保留原有空掩码损失与双空Dice约定。此次没有根据模型输出推断、删除或补画标签。

## 版本与旧结果边界

- 数据划分协议仍为`fundus_image_stratified_70_10_20_v1`，成员SHA256仍为`ee3048ee822cca17828531d05d22bb33741217633ff2861699834ce6370d4f6f`。
- 新标签协议独立进入实验配置指纹。模型形状、划分或优化器相同，也不能从旧盘缘任务的checkpoint续训。
- 结果JSON、最佳checkpoint、最新checkpoint及辅助最佳P checkpoint的`data_split.labels`记录目标定义和通道顺序；逐轮评估日志记录`label_protocol`。
- 新结果默认写入`result/SAM/full_od_oc_70_10_20/<方法>/`。汇总工具默认使用该目录，并拒绝把不同标签协议的已完成结果或评估日志混入同一张表。
- 旧任务的“OD Dice”测量盘缘，不能直接改名作为完整OD成绩。正式比较需要各方法按新任务重新训练；本次没有启动GPU实验。

固定划分文件里的`label_policy`保留了准备清单时的历史说明，它描述旧存储通道和当时的使用方式。当前有效监督定义由单独的标签协议给出，不根据该历史字段切回盘缘任务。

## 全量验证

验证产物位于`dataset/SAM-Fundus/labels/full_od_oc_v1/`：

- `label_protocol.json`：标签定义、实现校验值、源划分校验值和目标索引校验值。
- `target_index.csv`：逐图原始标签哈希、有效目标哈希、完整OD/OC像素数及增加的OD像素数。
- `verification.json`：全部标签与四折真实加载路径的检查结果。

全部2971张标签满足OC包含关系，OC目标逐像素保持不变；2742张非空OC图像的OD补入杯区域，229张空OC图像的标签不变。四折中训练、验证、测试与U的40条加载路径均使用同一转换。源标签与固定成员清单的校验值均保持一致。

```bash
# 重新核查全部有效标签和四折实际数据加载路径；不训练模型
python tools/sam/verify_sam_labels.py

# 只检查新任务的启动命令
SAM_PLAN_ONLY=1 bash run_sam_benchmark.sh 0 fedavg_sam all

# 汇总新任务结果
python tools/sam/summarize_sam.py --save_dir result/SAM/full_od_oc_70_10_20 --print
```

患者隔离是另一项独立问题：当前仍是图像级划分，G1020缺少患者映射。本次标签统一没有使该划分成为患者级划分。

## 文献依据

[M-Net，IEEE TMI 2018，第III-A.4节](https://arxiv.org/pdf/1801.00926)明确指出杯像素同时属于盘标签，并采用两通道多标签分割；这支持完整OD包含OC的目标定义。[Medical SAM Adapter的公开REFUGE实现](https://github.com/ImprintLab/Medical-SAM-Adapter/blob/main/dataset/refuge.py)分别读取disc/cup掩码，形成两个通道；其通道顺序为OC/OD，本项目固定为OD/OC，是明确记录的接口约定。

两通道二值目标是本项目统一对照的实现选择，并不表示三类背景/盘缘/视杯的建模形式无效；采用三类形式时，同样需要恢复完整OD后才能评价完整视盘。
