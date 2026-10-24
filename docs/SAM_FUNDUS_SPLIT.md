# 本项目SAM：固定图像级70/10/20划分

当前协议为`fundus_image_stratified_70_10_20_v1`，适用于本项目全部SAM方法及四折留一客户端实验。划分种子固定0，独立于模型训练种子；所有方法复用相同成员清单。

当前有效标签任务为`fundus_full_od_oc_v1`：加载时将盘缘/视杯源掩码转换为完整OD/OC，详见[标签任务说明](SAM_FULL_OD_OC.md)。数据划分版本与标签任务版本分别记录。

2026-10-20补查：已归档G1020公开元数据并实现可信患者映射的接入、分组和校验入口；真实映射仍缺失，默认划分未切换。检查范围、限制和后续命令见[G1020患者映射核查](SAM_G1020_PATIENTS.md)。

## 实际数量

| 客户端 | train | validation | test | 留出时U |
|---|---:|---:|---:|---:|
| REFUGE | 840 | 120 | 240 | 1200 |
| ORIGA | 455 | 65 | 130 | 650 |
| G1020 | 714 | 102 | 204 | 1020 |
| Drishti-GS1 | 71 | 10 | 20 | 101 |
| 合计 | 2080 | 297 | 594 | 2971 |

采用整数最大余数法分配70%/10%/20%，并列时依次优先train、validation、test。Drishti-GS1的101张导致小幅整数偏差。每折只训练其余三个客户端；留出客户端全部图像只用于U，不取它的train或validation参与训练、选轮或调参。

## 分层规则

保留全部2971张图像。按客户端单独分层：先分空/非空OC掩码，再将非空OC样本按“OC面积/两个存储通道的并集面积”分为最多四个分位档。这是掩码面积比，不是临床垂直杯盘比。各分层按70/10/20做协调取整，以保证客户端总数量准确且分层比例接近一致；层内按`SHA256(seed:client/filename)`排序后确定成员。整个过程不使用模型预测或测试成绩。

G1020的229张空OC掩码分别分配为train 160、validation 23、test 46；791张非空OC分别为554、79、158。其他三个客户端没有空OC。完整分层统计和阈值见manifest。

## 数据范围与已知限制

- 原始数据根目录为`/public/xingyuezhao/research/icml/list/Fundus_1024`；共享的`dataset_fold_splits.json`只用于核对完整图像清单，保持不变，其他项目仍可沿用其原划分。
- 准备阶段逐一读取并校验全部图像与掩码，保存文件字节及数组内容的SHA256。本数据没有发现完全相同的处理后图像。
- **这是图像级划分，不保证患者级独立。**G1020原论文指出1020张图像来自432位患者，每人1–12张；本地数据未提供可验证的图像到患者映射，因此没有按文件名或相邻编号臆测患者。若取得映射，应创建另一个患者级协议并重新划分。
- **存储标签与有效目标分开记录。**共享源文件仍为盘缘/OC两个通道；当前公共加载器统一返回`OD=通道0 OR 通道1`、`OC=通道1`。这一转换对所有SAM方法和所有阶段生效，并由独立标签协议进入断点校验。固定划分文件保留了准备阶段的历史`label_policy`字段，不用该字段决定当前有效目标。
- 保留G1020空OC样本，原有双空Dice约定不变；没有自行删除、补画或忽略标签。可见性/标注语义的原始审计见[划分前核查](../dataset/SAM-Fundus/audit_70_10_20/ASSESSMENT.md)。

## 清单、入口及恢复

清单目录：`dataset/SAM-Fundus/splits/image_70_10_20_seed0_v1/`。

- `assignments.csv`包含客户端、文件名、分层、新集合及图像/标签校验信息。
- 各客户端子目录分别包含`train.csv`、`validation.csv`、`test.csv`。
- `manifest.json`记录固定种子、协议、数据来源、实际数量、分层阈值及限制。
- `verification.json`记录四折真实加载、源数据保留和分层检查结果。

成员清单SHA256：`ee3048ee822cca17828531d05d22bb33741217633ff2861699834ce6370d4f6f`。

`datautil/fundus_sam.py`默认读取固定清单，缺少清单时直接报错，不回退到80/10/10或按训练seed随机重划。启动时校验源清单和生成清单的SHA256以及每个源文件的大小/mtime；mtime变化时重新计算该文件SHA256，完整内容复核可显式运行下方命令。

划分协议、实际成员SHA256与标签协议共同进入checkpoint配置指纹；结果JSON、最佳checkpoint、最新checkpoint和辅助最佳P checkpoint均记录划分与有效标签信息。旧80/10/10断点及旧盘缘任务断点不能续训到当前任务。新结果默认写入`result/SAM/full_od_oc_70_10_20/<方法>/`，原结果目录保留。

Python入口允许`--fundus_split_dir`指定另一个已准备的清单目录；Shell入口对应`SAM_SPLIT_DIR`。`SAM_SAVE_DIR`仍可显式覆盖结果目录。汇总工具默认使用新的70/10/20结果目录。

```bash
# 复核清单及全部原始文件；不训练模型
python tools/prepare_fundus_split.py \
  --root /public/xingyuezhao/research/icml/list/Fundus_1024 \
  --verify-only --verify-content

# 从原始图像和掩码重新生成到另一个目录；正式清单不能被覆盖
python tools/prepare_fundus_split.py \
  --root /public/xingyuezhao/research/icml/list/Fundus_1024 \
  --output /tmp/fundus_split_reproduction --seed 0

# 只检查启动计划，不启动训练
SAM_PLAN_ONLY=1 bash run_sam_benchmark.sh 0 fedavg_sam all

# 新协议结果汇总
python tools/sam/summarize_sam.py --save_dir result/SAM/full_od_oc_70_10_20 --print
```

这次修改没有启动GPU训练，也没有改写共享原始数据、原始划分或已有实验结果。
