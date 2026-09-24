# GDRBench：保留官方训练集，平分 crossval

六个客户端保持为 APTOS、DEEPDR、FGADR、IDRID、MESSIDOR、RLDR。每个可见客户端完整使用 GDRBench 发布的 `*_train.txt`，不再从训练集中抽取验证数据。将 `*_crossval.txt` 按 DR 等级分层，平分为 validation 和 test；奇数时 validation 向下取整，多出的一张归 test。

固定划分种子为 **0**，与训练种子 `CLIP_SEED` 独立。先按路径排序，再调用 `sklearn.model_selection.train_test_split(test_size=0.5, random_state=0, stratify=labels)`；所有方法、训练种子和留一折复用同一划分。原始清单和图像不改写。

| 客户端 | 官方 train（不变） | 官方 crossval | 新 validation | 新 test | 总数 |
|---|---:|---:|---:|---:|---:|
| APTOS | 2,921 | 741 | 370 | 371 | 3,662 |
| DEEPDR | 1,600 | 400 | 200 | 200 | 2,000 |
| FGADR | 1,454 | 388 | 194 | 194 | 1,842 |
| IDRID | 413 | 103 | 51 | 52 | 516 |
| MESSIDOR | 1,384 | 360 | 180 | 180 | 1,744 |
| RLDR | 1,281 | 312 | 156 | 156 | 1,593 |
| 合计 | 9,053 | 2,304 | 1,151 | 1,153 | 11,357 |

整体约为 **79.71% / 10.13% / 10.15%**，不为了凑比例调整官方训练成员。

每折用五个可见客户端的 train 训练、validation 计算选模指标 X、test 评价 G/P。留出客户端没有训练或选模角色，其 **train + crossval 全部图像**用于 U。因此上表是每个数据源作为可见客户端时的三分方式，不是将留出客户端也分配给训练。

这应表述为“沿用 GDRBench 官方训练划分，并将官方验证集二分为验证与本地测试集”。官方代码对源域使用 train/crossval，对目标域合并二者测试；新增加的源域本地 test 是本项目的联邦评估适配，不能称为官方原始 80/10/10 三分。

加载器拒绝同一数据源内部重复路径、train/crossval 路径重叠、非法标签或无法分层平分的清单。这里验证的是**图像路径不重叠**；没有从清单中获得完整患者身份，也没有进行图像内容去重，不能据此声称患者隔离或异名重复图像已排除。官方 train 保持不变，包括其原有的数据组成。

实现位于 `datautil/prepare_data.py` 的 `_load_gdr_partitions`、`fed_gdr` 和 `fed_gdr_w`。`fed_gdr_w` 只汇总可见客户端官方训练数据。启用 `--record_details` 的实验记录实际样本清单、固定划分种子、12 个源清单的 SHA256 和相对路径/标签组成的划分指纹。协议名为 `gdr_official_train_crossval_halves_v1`；旧约 70/10/20 checkpoint 与新划分不兼容。

启动脚本默认输出目录为 `CLIP_v3/GDR_official_train_crossval_halves/`；显式设置 `CLIP_SAVE_DIR` 时也应使用独立目录。加载器要求解压后的 `FedGDR/FundusDG_mini/`，`CLIP_DATA_ROOT` 指向 `FedGDR/` 的父目录。

依据：

- [GDRBench 发布的划分清单](https://github.com/chehx/DGDR/tree/main/GDRBench/splits)
- [官方数据加载实现](https://github.com/chehx/DGDR/blob/main/dataset/GDRBench.py)
- [GDRBench 数据说明](https://github.com/chehx/DGDR/blob/main/GDRBench/README.md)

本地 `FedGDR.tar` 中所选六域的 12 个 train/crossval 清单已与官方 GitHub tree `10f339748de69bd2f4b1bec49858eef95082679c` 的对应 Git blob SHA1 核对一致。该核对确认清单来源，不代表完成患者身份或图像内容审计。
