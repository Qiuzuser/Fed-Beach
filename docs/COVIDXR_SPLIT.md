# 四源胸片清理与固定划分

本协议使用 QU、GZ、UMontreal、RSNA 四个客户端，编号依次为 0、1、2、3。
Pakistani 不参与，但不删除其原始数据。这是自定义的联邦标签异构协议，
不是沿用原论文的五客户端数据量或各来源原始划分。

## 本次实际审计结果（2026-09-24）

已扫描 67,073 张纳入候选，未检出解码失败。全部匹配关系为 22,086 条，
其中 36 条为精确 RGB 匹配、22,050 条为近重复候选。
跨源 21,940 条全部涉及 QU：

| 来源对 | 近重复候选对数 |
|---|---:|
| QU / GZ | 5,199 |
| QU / RSNA | 16,429 |
| QU / UMontreal | 312 |

对数不等于独立图像数。抽查了 17 对，覆盖最低相关性、各来源/类别组合和裁剪候选，
确认抽查样本包含缩放、裁剪或亮度变化的副本；未逐对人工确认所有候选。
对照图保存在数据审计目录的 `covidxr_review_0.png` 至 `covidxr_review_2.png`。
另发现 GZ 原始三个集合之间有 170 个患者文件名前缀重叠，故重新按完整组分配。

优先保留原始来源、排除 QU 副本后，最终固定清单为：

| 客户端 | 保留总数 | train | validation | test | 状态 |
|---|---:|---:|---:|---:|---|
| QU | 11,966 | — | — | — | 缺类、缺患者 ID，未分配 |
| GZ | 5,824 | 4,659 | 583 | 582 | 已按文件名前缀及图像家族分组 |
| UMontreal | 596 | 475 | 61 | 60 | 已按患者及图像家族分组，各集合包含三类 |
| RSNA | 26,682 | 21,346 | 2,668 | 2,668 | 已按 patientId 及图像家族分组 |

QU 原始 Non-COVID 类 11,263 张全部进入跨源隔离清单；保留图像只剩
COVID-19 11,603 张、Normal 363 张。未擅自将其改成二分类客户端，
也未补造患者 ID。因此四客户端协议仍是未就绪状态，不能启动正式训练。
UMontreal 共 950 条元数据记录，纳入 613 张候选，图像去重后保留 596 张。
No Finding 仅 8 张，划为 4/2/2；不缺类不代表统计量已足够稳定。

已检测到的匹配边不存在两端同时保留；已知患者分组没有跨来源或跨集合。
这些结论不覆盖未知患者身份及相似度筛查的漏检。
最终 `assignments.csv` 的 SHA256 记录于同目录 `manifest.json`，不使用
`assignments.first_draft.csv` / `manifest.first_draft.json` 两个保留的开发初稿。

所有方法和训练随机种子读取同一份 `assignments.csv`，不在加载时重新随机划分。
每折留出一个源，可见源使用 train/validation/test，留出源清理后的全部合格图像只用于 U。
被隔离的原始图像不能重新加入 U。验证选模仍只用可见客户端。

## 类别和元数据

| 客户端 | 本地类别，按标签 0、1、2 顺序 | 患者分组依据 |
|---|---|---|
| QU | COVID-19 / Non-COVID Pneumonia / Normal | 当前缺少患者映射，图像编号不能代替患者 ID |
| GZ | Normal / Pneumonia | `person数字`、`IM-数字`、`NORMAL2-IM-数字` 文件名前缀 |
| UMontreal | COVID-19 Pneumonia / Other Pneumonia / No Finding | `metadata.csv` 的 `patientid` |
| RSNA | Normal / Abnormal without Lung Opacity / Lung Opacity | `stage2_train_metadata.csv` 的 `patientId` |

GZ 的 `IM-...` 和 `NORMAL2-IM-...` 保留各自命名空间。这是有文件名依据的保守分组，
不是独立核实过的医院患者索引。QU 无患者 ID 的图像会明确记为空值，不伪造患者身份。
RSNA 的多条检测框记录合并成一张图像；同一 patientId 的类别冲突会报错。
RSNA 的肺部阴影不自动改名为肺炎，UMontreal 的 No Finding 不自动改成 Normal。
各客户端训练与评价使用自己的类别及顺序；池化辅助接口显式映射到全局标签，且排除留出源。

UMontreal 使用 `csv.DictReader` 按列名读取，支持带逗号、引号和换行的临床说明。
当前纳入规则为：

- `modality == X-ray`；仅 PA、AP、AP Supine、AP Erect，排除 CT 和侧位等视图。
- `Pneumonia/.../COVID-19` 归入 COVID-19 Pneumonia。
- 病因明确的其他 `Pneumonia/...` 归入 Other Pneumonia；不把仅标 `Pneumonia` 的记录直接假定为非新冠。
- `No Finding` 且未明确记录 PCR 阳性的图像保留为 No Finding；未记录或 Unclear 不等于 PCR 阴性。
- 排除未定标签、所选任务以外疾病、缺少患者 ID、缺图，以及疾病标签与 PCR 明显不一致的记录。

其中 No Finding 与 PCR 阳性本身并不矛盾：感染者可以没有可见影像异常。
隔离这部分是本次疾病类别比较的保守纳入规则，不应在论文中说它们是错误标注，
也不能将余下 No Finding 称为经 PCR 确认的健康人。所有原始字段和排除原因保留在清单中。

## 重复图像和患者隔离

`tools/prepare_covidxr_split.py` 在 CPU 上执行以下检查，原始图像不移动、不修改、不删除：

1. 文件字节 SHA256、EXIF 转正后的 RGB 像素 SHA256、解码成功与尺寸检查。
2. 原图、中心 90%/80%/70% 裁剪、四角 85% 裁剪及水平镜像的感知哈希；
   汉明距离不超过 6 的候选再检查内部区域的归一化像素相关性，阈值 0.985。
   所有图像先归一到统一尺寸，因此能覆盖一部分重编码、缩放、裁剪和镜像副本。
3. 近重复只标记为候选，不声称经过人工逐对确认为同一患者。
   已知患者 ID 与图像匹配共同组成连通家族。QU 是汇编来源，
   与其他源匹配时优先保留有患者记录的原始来源，排除 QU 侧该家族全部记录；
   不能两侧都保留，也不必把原始来源的整位患者一并丢弃。
   如果多个原始来源之间也共享家族，则整个家族隔离。
   同源重复家族保留分辨率最高的一张，图像标签冲突的家族隔离。
4. 同一已知患者、同一匹配图像家族不能跨 train/validation/test 或来源。
   每源以 80/10/10 为软目标按完整组分配，同时兼顾类别比例。
   每类每集合至少两个分组；不足六个独立分组的客户端留在 `unassigned.csv`，
   其他客户端完成划分，但整体清单标记为不可正式训练，不靠复制图像或拆患者补齐。

预设变换和相似度阈值无法穷尽任意裁剪、反色、增强、截图，
也无法识别同一未知患者的不同时间点胸片。因此“未检出重复”不能写成“绝对无泄漏”。
这里的预处理会读取所有来源的身份、类别和图像以构建独立清单，
不会用留出源的模型效果选择阈值、训练参数或 checkpoint。

## 准备与复用

默认根目录为 `/data/zlh/databases/FL-COVID-XR`，当前指向 `FL-COVID-XR-no-SIIM`。
默认产物目录为数据根目录下的 `splits/four_sources_audited_seed0_v1/`。

```bash
python tools/prepare_covidxr_split.py \
  --root /data/zlh/databases/FL-COVID-XR --workers 4
```

可分别用 `--audit-only` 做图像扫描、`--match-only` 做重复匹配。完成的扫描和匹配可复用，
原始清单或审计文件变化会报错，避免不同方法悄悄使用不同数据。
新患者映射或纳入规则应使用新的 `--output` 目录，不能覆盖旧实验协议。

若获得 QU 原始患者对应表，提供以下 CSV 后重新准备：

```text
relative_path,patient_key,evidence
QU/.../images/example.png,original_source:patient_id,原始元数据文件及对应字段
```

`patient_key` 必须来自真实记录；同一患者的所有图像必须共用 ID，跨源已知同一患者也应共用 ID。
不能简单把图像文件名改作 patient_key。工具要求路径唯一、证据非空，并拒绝与已有患者身份矛盾的映射。

```bash
python tools/prepare_covidxr_split.py \
  --root /data/zlh/databases/FL-COVID-XR \
  --patient-map /path/to/verified_patient_map.csv \
  --output /data/zlh/databases/FL-COVID-XR/splits/four_sources_verified_v2
```

训练入口支持 `--covidxr_split_dir PATH`。默认启动脚本为四折，
使用新结果目录 `CLIP_v3/COVIDXR_four_sources_audited/`；所有方法启用完整配置记录。
数据协议名和划分 SHA256 进入恢复指纹，旧五源或旧成员划分的 checkpoint 不兼容。

## 审计产物

| 文件 | 内容 |
|---|---|
| `inventory.csv`、`image_audit.json` | 候选图像、原标签、患者证据、哈希、图像审计统计 |
| `metadata_exclusions.csv` | 每条被排除的元数据及原因 |
| `duplicate_edges.csv`、`duplicate_pairs.csv` | 匹配类型、分数、变换方向、两端来源/路径/患者信息 |
| `duplicate_audit.json` | 重复筛查方法、计数、限制及清单哈希 |
| `cleaning_decisions.csv` | 每张候选图像的保留或隔离理由及连通家族 |
| `assignments.csv`、各源的三个集合 CSV | 固定数据划分；缺类客户端的 split 为空，其三个集合 CSV 只有表头 |
| `unassigned.csv` | 因缺类而没有分配集合的保留图像，不能用于正式训练 |
| `manifest.json`、`README.md` | 逐源逐类数量、划分指纹、正式训练就绪状态与限制 |
| `unresolved_patient_ids.csv` | 保留图像中还需补充患者证据的记录 |

当存在缺类客户端或仍有保留图像缺少可验证的患者 ID 时，清单标记
`ready_for_strict_patient_training=false`，默认加载器拒绝正式训练。
这份划分只能作为待补身份的候选清单，不能称为已证明患者完全隔离的数据集。
