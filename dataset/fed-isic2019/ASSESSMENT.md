# Fed-ISIC2019：CLIP 联邦实验适用性核查

结论：六个来源客户端的边界适合本项目的联邦医学图像分类与 G/P/U 比较，但应处理重复图像、标签冲突和病灶级交叉，并固定缺类客户端的指标口径。2026-10-20补充核查发现，原始train/test还存在2,302个共享病灶。下文保留原始数据的核查记录；用户确认后的清理与7∶1∶2固定划分已完成，见本文末尾和[划分说明](../../docs/ISIC2019_SPLIT.md)。

## 下载与来源

- 数据集：[flwrlabs/fed-isic2019](https://huggingface.co/datasets/flwrlabs/fed-isic2019)
- 固定版本：`d1457caea44f57dfe855bcf67e2ec09bb06781e9`
- 本地目录：`/public/xingyuezhao/research/icml/综述code/dataset/fed-isic2019`
- 两个 Parquet 文件共 143,843,380 bytes（137.18 MiB）；原始文件未改写。
- 两个数据文件的 SHA-256 均与 Hugging Face LFS 公布的哈希一致；README 和 .gitattributes 也通过源 Git blob 校验。
- 原始数据卡标注许可为 CC-BY-NC-4.0。该版本源于 [FLamby Fed-ISIC2019](https://owkin.github.io/FLamby/fed_isic.html)，使用时应引用相关数据集和 FLamby。
- 来源、下载时间与完整文件哈希见 `download_manifest.json`。

## 数据完整性与客户端

23,247 条记录全部成功解码为 RGB JPEG，短边均为 224 像素；实际宽度 224–337、高度224。该版本为预处理后的图像，不能描述为原始高分辨率 ISIC 图像。

全部23,247条记录的图像ID、标签、客户端和原始划分均与下载的 FLamby 参考元数据一致。参考元数据及其来源哈希保存在 `source_metadata/`。

| 客户端 | 原始 train | 原始 test | 合计 | 全部数据中类别数 | test 中类别数 |
|---|---:|---:|---:|---:|---:|
| 0 | 9,930 | 2,483 | 12,413 | 8 | 8 |
| 1 | 3,163 | 791 | 3,954 | 6 | 5 |
| 2 | 2,691 | 672 | 3,363 | 8 | 7 |
| 3 | 1,807 | 452 | 2,259 | 8 | 7 |
| 4 | 655 | 164 | 819 | 3 | 3 |
| 5 | 351 | 88 | 439 | 6 | 4 |
| 合计 | 18,597 | 4,650 | 23,247 | 8 | — |

客户端由来源信息划分，并非人工随机 IID 划分。FLamby 将来源列为 BCN、HAM_vidir_molemax、HAM_vidir_modern、HAM_rosendahl、MSK、HAM_vienna_dias；其中包含同一来源体系的不同采集子域，不应笼统写成六家相互独立的医院。

## 标签映射与类别分布

Hugging Face 的 ClassLabel 名称仅为数字。以下映射已逐记录对照 FLamby 元数据中的 MEL/NV/BCC/AK/BKL/DF/VASC/SCC one-hot 字段核实。

| ID | 缩写 | 英文类别 | 样本数 |
|---|---|---|---:|
| 0 | MEL | Melanoma | 4,185 |
| 1 | NV | Melanocytic nevi | 11,326 |
| 2 | BCC | Basal cell carcinoma | 3,323 |
| 3 | AK | Actinic keratosis | 867 |
| 4 | BKL | Benign keratosis | 2,426 |
| 5 | DF | Dermatofibroma | 239 |
| 6 | VASC | Vascular lesions | 253 |
| 7 | SCC | Squamous cell carcinoma | 628 |

最大客户端样本数约为最小客户端的28.28倍；客户端1的NV占94.08%。因此应报告 balanced accuracy、每类召回率、类别支持数，并可补充 Macro-F1/ACC。缺少真值样本的类别如何进入宏平均必须固定，不能静默切换指标定义。

留一客户端核查结果：六种留出方式下，其余五个客户端的原始训练集均覆盖全部8类；未发现目标客户端存在而源训练集完全缺失的类别。该结果支持进行六次留一客户端的未见域评价，但各目标客户端的类别分布和类别覆盖仍不同。

## 重复与标签冲突

图像编码字节 SHA-256 与解码后 RGB 像素 SHA-256 得到一致结果：

- 49组完全重复图像，共98条记录；去除重复副本前共有23,198组唯一图像内容。
- 其中17组跨越原始 train/test：客户端0有16组，客户端5有1组。
- 未发现跨客户端的完全重复图像。
- 2组相同图像内容对应不同标签，且都在客户端0。

| 组 | 图像记录 | 划分 | 标签 |
|---|---|---|---|
| 1 | ISIC_0067502.jpg | train | 0：Melanoma |
| 1 | ISIC_0067980.jpg | test | 1：Melanocytic nevi |
| 2 | ISIC_0069013.jpg | test | 1：Melanocytic nevi |
| 2 | ISIC_0071017.jpg | test | 0：Melanoma |

这些记录与上游元数据一致，属于来源数据中需要核验的问题，并非下载或标签转换失败。初次核查阶段未改标签、去重或重划数据；后续已按用户确认的规则处理，详见文末。

正式实验建议：保留原始快照；另建带版本号的清洗与划分清单，将相同内容的图像分组处理，消除 train/validation/test 之间的完全重复；对标签冲突组核验来源，未解决前从主实验中排除并报告数量。不要根据模型预测决定哪一个标签正确。

## 对 CLIP 实验的意义

1. 该数据有图像和疾病类别，适合通过固定类别文本提示进行 CLIP/BiomedCLIP 分类；它不是原生图文配对预训练数据。
2. 建议保留6个来源客户端，固定8类英文标签映射与文本模板，并采用所选CLIP模型的预处理。
3. G/P 使用可见客户端的独立测试数据，U 使用完整留出客户端；留出客户端不能参与选模或调参。
4. 上游仅提供 train/test，没有 validation。正式实验需要另建固定验证划分，所有方法复用同一清单；如从原始test中再切validation，必须说明已改变官方test口径。
5. 下载版本本身不含 patient_id/lesion_id；补充核查已通过原始ISIC2019元数据恢复全部图像的lesion_id，但仍未获得patient_id，不能将病灶独立描述为患者独立。近重复图像尚未全面排除。

## 2026-10-20补充：客户端边界与病灶分组

[FLamby补充材料附录H.1、表8](https://papers.nips.cc/paper_files/paper/2022/file/232eee8ef411a0a316efa298d7be3c2b-Supplemental-Datasets_and_Benchmarks.pdf)明确说明，6个客户端来自4个机构，其中维也纳同一机构的3种成像系统单独作为客户端。

| 客户端 | 机构／采集系统 | 原始图像数 |
|---|---|---:|
| 0 | Hospital Clínic de Barcelona | 12,413 |
| 1 | Medical University of Vienna，MoleMax HD | 3,954 |
| 2 | Medical University of Vienna，DermLite FOTO | 3,363 |
| 3 | Cliff Rosendahl 的皮肤癌诊所 | 2,259 |
| 4 | Memorial Sloan Kettering Cancer Center | 819 |
| 5 | Medical University of Vienna，Heine Dermaphot | 439 |

该六域划分同时体现来源机构、采集设备、类别比例和数据量差异。它有公开基准依据，但六折留一客户端只能统一称为未见来源／采集域评价；留出维也纳的某一个设备客户端时，其他维也纳设备仍可能参与训练，不能一概称为未见医院评价。

本次从原始ISIC2019的Training_Metadata.csv按图像ID联回lesion_id：

- 全部23,247张图像匹配成功，对应11,847个病灶ID。
- 5,059个病灶有多张图像。
- 2,302个病灶同时出现在原始train和test中；这些是病灶重叠，区别于前文17组完全相同图像的跨划分重叠。
- 9个病灶、共26张图像跨客户端，全部涉及客户端1和2。
- 按表8合并为4个机构后，未发现跨机构的相同病灶ID；这不证明患者级独立。

元数据快照和SHA-256见`source_metadata/ISIC_2019_Training_Metadata.csv`及`client_partition_audit.json`。逐图病灶映射见`lesion_index.csv`，交叉组见`lesion_overlap_groups.csv`。这些文件描述原始数据；新实验划分单独保存，没有改写原始Parquet。

可供后续协议选择的方案：

1. 主实验保留官方6个来源客户端，按病灶ID与完全重复图像内容的关联分组重划train/validation/test；跨客户端的9个病灶组另行排除或按折排除源端重叠，明确记录规则和样本变化。
2. 更严格的机构泛化补充实验：保留6客户端，但按`{0}`、`{1,2,5}`、`{3}`、`{4}`四个机构组整体留出。训练客户端数量会随折变化，所有方法必须使用相同折。
3. 也可将1、2、5合并为一个维也纳客户端，建立4机构的独立协议；合并后原始规模为12,413、7,756、2,259、819。这是自定义协议，不应标为原始FLamby六客户端结果。
4. IID或Dirichlet划分适合异质性对照；若同时测试真实未见域，应先留出真实来源／机构，再仅对可见来源构造合成客户端。随机划出一个客户端不足以证明未见机构泛化。

## 文件与复核

- `data/train-00000-of-00001.parquet`、`data/test-00000-of-00001.parquet`：原始数据。
- `download_manifest.json`：固定HF版本、来源、大小及校验值。
- `label_mapping.json`：核实后的8类名称。
- `data_audit.json`：全部计数、标签支持、重复和冲突详情。
- `image_audit_index.csv`：逐记录图像ID、客户端、类别、尺寸及两种内容哈希。
- `tools/audit_isic2019.py`：可复现核查脚本。

现有加载器期望的目录布局与本次下载一致，数据父目录应设置为：

```bash
export CLIP_DATA_ROOT='/public/xingyuezhao/research/icml/综述code/dataset/'
```

初次下载核查未修改训练入口或划分协议；后续处理见下节。

## 已完成：病灶／内容隔离与7∶1∶2划分

在保留六个原始客户端的前提下，新增`source_metadata/ISIC_2019_Training_GroundTruth.csv`并逐图核验官方标注。所有HF标签与官方文件相同；两个相同图像的冲突对在官方文件中仍分别标注MEL/NV，未猜测或修改诊断。按病灶ID与图像内容的传递关系排除冲突组和跨客户端组，再去掉一致标签的重复副本。

| 处理结果 | 图像数 |
|---|---:|
| 原始 | 23,247 |
| 排除跨客户端9个病灶组 | 26 |
| 排除未解决标签冲突的关联组 | 4 |
| 去掉其余重复副本 | 47 |
| 保留 | 23,170 |
| train / validation / test | 16,219 / 2,317 / 4,634 |

固定清单目录：`splits/lesion_70_10_20_seed0_v1/`。`inventory.csv`记录每张原始图像的去向；`excluded.csv`记录77条排除／去重记录及原因；`assignments.csv`与`client_0/`至`client_5/`记录正式成员；`manifest.json`保存数据来源、校验值、计数、类别支持和稀有类别规则。固定划分seed=0独立于训练种子。留出客户端使用其全部保留图像作为U，且不参与训练和选模。

以上为首版v1清理记录。原始病灶重叠报告保留用于公开说明数据变化，不代表新清单仍存在这些重叠。

## v2：改善病灶组数量和每组照片数分布

当前正式清单为`splits/lesion_70_10_20_seed0_v2/`，旧版v1目录完整保留。保留图像、标签、客户端、关联组与排除清单不变，仍为23,170张，图像数量仍为16,219/2,317/4,634。新版在各客户端内同时对齐图像数与病灶组数，平衡各类别的两种数量，再按每组照片数分层分配。

以C5为例，训练/验证/测试的组数从149/44/85变为194/28/56，每组平均照片数从2.054/1.000/1.024变为1.577/1.571/1.554。各客户端的详细对比保存在v2目录的`balance_comparison.json`、`balance_comparison.csv`；六折加载和完整性核查见`verification.json`。

训练加载器默认读取v2并校验SHA256；默认新结果目录为`CLIP_v3/ISIC_lesion_70_10_20_v2/`。未启动训练。该六客户端设置用于未见客户端/采集域比较，维也纳三个设备客户端不等于三家独立医院；文献核查与机构整体留出的建议见[客户端协议说明](../../docs/ISIC2019_CLIENT_PROTOCOL.md)。
