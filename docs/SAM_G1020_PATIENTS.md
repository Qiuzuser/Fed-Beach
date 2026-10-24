# G1020 患者映射核查与接入

**截至2026-10-20，真实患者映射尚未找回，正式数据仍为图像级划分。全量核验状态为`UNVERIFIABLE_MISSING_PATIENT_MAPPING`，不能声称患者独立，也未证明存在多少患者重叠。** 已检查全部1020份原始标注和另一公开汇总版本的患者字段，并提供了映射接入及独立性验证入口。

## 核查结果

[G1020原始论文](https://arxiv.org/abs/2006.09158)记载1020张图像来自432位患者，每位1–12张；分类实验采用患者级六折交叉验证。论文中的总人数不能用于反推每张图的患者归属。

| 核查来源 | 实际检查范围 | 结果 |
|---|---|---|
| 本地原图 | 全部1020张JPEG的附带元数据 | 只有JFIF信息，没有EXIF或注释患者字段 |
| [Kaggle镜像](https://www.kaggle.com/datasets/arnavjain1/glaucoma-datasets) | G1020完整8201条文件目录 | 唯一表格为G1020.csv；其余为原图、标注及派生图像 |
| G1020.csv | 全部1020行，与本项目1020张图一一对应 | 只有imageID、binaryLabels，不能确定患者 |
| 原始标注JSON | 已通过压缩包范围读取补齐并检查1020/1020份；逐项核对原ZIP的CRC32与大小 | 只有图像路径、轮廓、颜色和空flags；没有患者字段 |
| [SMDG公开汇总版本](https://www.kaggle.com/datasets/deathtrooper/multichannel-glaucoma-benchmark-dataset) | `metadata - standardized.csv`中全部1020条G1020记录，与本地原图逐一对应 | 存在`patient_id`列，但1020行全部为空；眼别、年龄等字段也未提供 |
| [FOCUS公开划分](https://github.com/dsrestrepo/FOCUS-Retinal-Benchmark/blob/main/Split_Data/labels_splits_g1020.csv) | 全部1020行 | 只有图像与集合信息，没有患者编号，不能作为患者独立的证据 |
| 原论文数据入口 | https://www.dfki.uni-kl.de/g1020 | 本次返回HTTP 404；归档查询没有取得可用入口 |
| Hugging Face、分割转换仓库、FLAIR说明及处理代码 | 已归档检查记录 | 未找到可验证的图像到患者映射；不能据此证明所有公开或作者持有版本均无映射 |

本轮全量材料和[验证报告](../dataset/SAM-Fundus/source_metadata/G1020/patient_verification_20261020/verification.json)保存在`patient_verification_20261020`，包括全部1020份标注、原始CSV、SMDG对应元数据、图像哈希、来源版本及SHA256。[上一轮330份标注的检查记录](../dataset/SAM-Fundus/source_metadata/G1020/patient_audit_20261020/audit_report.json)作为历史记录保留。

全部1020张原始JPEG的文件哈希、解码RGB像素哈希均无重复，跨集合完全重复组数为0。感知哈希检索仅产生图像相似性候选，不产生患者身份；即使感知哈希相同，图像也可以存在明显差异。**零完全重复照片不等于零重复患者**。

## 当前清单的验证入口

```bash
python tools/verify_g1020_patient_isolation.py \
  --root /public/xingyuezhao/research/icml/list/Fundus_1024 \
  --metadata-zip dataset/SAM-Fundus/source_metadata/G1020/patient_verification_20261020/complete_original_metadata.zip \
  --smdg-csv dataset/SAM-Fundus/source_metadata/G1020/patient_verification_20261020/smdg_g1020_metadata.csv \
  --raw-image-index dataset/SAM-Fundus/source_metadata/G1020/patient_verification_20261020/original_image_index.csv \
  --raw-images /public/xingyuezhao/research/icml/list/Fundus/G1020/images \
  --output /tmp/g1020_patient_verification.json
```

当前运行返回退出码3：缺少患者映射，不能验证。`patient_overlap_groups=null`代表未知，不能写成0；`patient_disjoint_verified=false`代表未通过身份信息核验，不代表已经证实患者重叠。验证工具不改变任何数据集合。

拿到可信映射后，在上述命令加入`--patient-map`和`--provenance`，即可检查**当前划分**：无患者跨集合时返回0；存在重叠时返回2，并输出具体跨集合清单。测试覆盖了身份缺失、患者隔离、患者重叠三个分支。重划仍使用下文单独的准备入口。

## 现在可以确认的状态

- 当前G1020仍为train/validation/test **714/102/204**，`patient_disjoint=false`。
- 当前正式成员SHA256仍为`ee3048ee822cca17828531d05d22bb33741217633ff2861699834ce6370d4f6f`。
- 完整OD/OC目标、原始数据和旧实验结果均保留；本次没有启动GPU训练。
- 不用相邻文件编号、相同诊断、图像相似性或随机编号冒充患者映射。多随机种子可以评估波动，不能证明不存在患者泄漏。

## 取得可信映射后的执行方式

需要从作者或可追溯的原始发布获得`filename,patient_id`表。同一人的双眼及不同随访必须使用同一匿名ID。已经准备了覆盖全部1020张图的[空映射模板](../dataset/SAM-Fundus/source_metadata/G1020/patient_audit_20261020/patient_mapping.template.csv)、[来源说明模板](../dataset/SAM-Fundus/source_metadata/G1020/patient_audit_20261020/patient_mapping.provenance.template.json)和[给作者的询问草稿](../dataset/SAM-Fundus/source_metadata/G1020/patient_audit_20261020/request_patient_mapping.md)，草稿未发送。

来源说明需要填写实际来源、确认匿名患者身份含义的依据，以及填好后的CSV文件SHA256。当前发布预期1020图、432患者、每人最多12图。**数量吻合只是完整性检查，不等于来源已被认证**；不得从图像名称或视觉聚类生成ID后填写为作者映射。

```bash
# 必须先取得并核验真实映射；空模板会报错，且不会生成患者划分。
python tools/prepare_fundus_patient_split.py \
  --root /public/xingyuezhao/research/icml/list/Fundus_1024 \
  --patient-map /path/to/verified_patient_mapping.csv \
  --provenance /path/to/verified_mapping_provenance.json \
  --output-root dataset/SAM-Fundus/splits/patient_mapping_release_v1 \
  --seeds 0 1 2
```

入口对每个种子生成独立、不可覆盖的清单。优先保证患者完整，再尽量达到714/102/204并平衡空/非空OC和已有面积分层；如果整患者约束导致精确数量不可行，会记录实际偏差和求解状态，不拆患者凑比例。其他三个客户端沿用原清单。

新协议为`fundus_g1020_patient_70_10_20_v1`；只记录`patient_disjoint_clients=["G1020"]`，总体仍不宣称所有客户端都实现患者隔离。加载器会重新检查患者不跨集合、图像覆盖和映射校验值。患者映射随清单归档，患者ID保留为字符串，避免丢失前导零。

训练时通过`--fundus_split_dir`或`SAM_SPLIT_DIR`显式指定新清单，并使用独立的`--save_path`或`SAM_SAVE_DIR`目录，例如`result/SAM/full_od_oc_g1020_patient_split0/<方法>/`。划分协议和成员SHA256进入checkpoint指纹；不能用图像级断点续训为患者级实验，汇总工具也拒绝将两种划分混入同一结果表。

划分种子与模型训练种子分别管理：种子0可作为预先确定的主划分，1、2作为划分敏感性分析；固定同一划分后再用模型训练seed 0、1、2评估训练波动。所有方法必须共享相同的对应清单，不能按测试表现挑选划分。当前尚未生成任何真实患者级清单。

如果最终无法取得映射，一个可讨论的替代协议是把G1020整库仅作为外部U测试集；这会改变当前四次留一客户端设计，因此本次未自动采用。
