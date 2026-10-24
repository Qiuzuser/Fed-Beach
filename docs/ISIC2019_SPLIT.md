# Fed-ISIC2019：清理后病灶独立的70/10/20划分

当前协议：`isic2019_lesion_content_70_10_20_v2`。保留FLamby/HF的六个自然客户端，固定病灶分组的train/validation/test，并同时平衡图像数、病灶组数及每组照片数的分布。原始Parquet仅作为图像存储，不覆盖、不移动；CSV通过`source_split`和`source_row`定位原始图像，`split`字段才是正式实验划分。v1目录完整保留供审计，默认训练入口使用v2。

## 来源与处理规则

- 数据：HF `flwrlabs/fed-isic2019`，固定revision `d1457caea44f57dfe855bcf67e2ec09bb06781e9`。
- 病灶：官方[ISIC2019 Training Metadata](https://isic-challenge-data.s3.amazonaws.com/2019/ISIC_2019_Training_Metadata.csv)，全部23,247张图像匹配到病灶ID。
- 标签：逐图对照官方[ISIC2019 Training GroundTruth](https://isic-challenge-data.s3.amazonaws.com/2019/ISIC_2019_Training_GroundTruth.csv)，与HF标签全部相符。该文件SHA256为`aa88e9638fe4df9ef330dc4ba22fa4bd475c44af692fffb870c73091ab25cdcd`。
- 先按相同`lesion_id`、图像编码字节SHA256或解码RGB内容SHA256建立传递关联分组。RGB哈希包含尺寸，避免不同形状的字节串被误判相同图像。
- 全局排除跨客户端的完整关联组：9个病灶、26张，涉及C1/C2。六折均使用同一排除清单。
- 两对完全相同图像的官方标签仍矛盾：`ISIC_0067502 / ISIC_0067980`和`ISIC_0069013 / ISIC_0071017`；它们涉及`BCN_0003560`、`BCN_0000237`，传递关联后为一个冲突组，4张全部排除。不按模型预测或主观判断改标签。
- 对其余一致标签的完全重复图像，保留字典序最小的image_id，去掉47个副本。不同照片即使属于同一病灶也保留，并进入同一集合。
- 合计移除77条原始记录，保留23,170张、11,835个仍有图像的病灶ID、11,834个独立关联组。

这是自定义清理后的联邦划分，不应称为FLamby原始train/test结果。病灶分组原则与[Gessert等的ISIC2019实验](https://pmc.ncbi.nlm.nih.gov/articles/PMC7150512/)一致；不同ID的重复图像需要额外关联，参考[皮肤病图像数据质量研究](https://doi.org/10.1038/s41597-025-04382-5)。本协议不声称患者级隔离，也未穷尽裁剪、缩放等近重复关系。

## 实际数量

| 客户端 | 来源 | 原始 | 保留 | train | validation | test |
|---|---|---:|---:|---:|---:|---:|
| C0 | Barcelona | 12,413 | 12,364 | 8,655 | 1,236 | 2,473 |
| C1 | Vienna / MoleMax HD | 3,954 | 3,945 | 2,762 | 394 | 789 |
| C2 | Vienna / DermLite FOTO | 3,363 | 3,346 | 2,342 | 335 | 669 |
| C3 | Rosendahl | 2,259 | 2,259 | 1,581 | 226 | 452 |
| C4 | MSK | 819 | 819 | 573 | 82 | 164 |
| C5 | Vienna / Heine Dermaphot | 439 | 437 | 306 | 44 | 87 |
| 合计 | | 23,247 | 23,170 | **16,219** | **2,317** | **4,634** |

总图像比例仍恰好为70%/10%/20%，各客户端的图像数量与v1相同。独立病灶关联组数量也按70/10/20取整；所有六个客户端均同时达到图像数量和组数量目标。不拆病灶、不复制图像、不移动客户端，不按训练或测试结果挑选划分。

v2分配采用分阶段整数规划。先以相等权重最小化客户端总图像比例和总组数比例相对取整目标的误差；再最小化各类别图像比例和组数比例的平均误差；最后固定每类在各集合中的图像数和组数，独立优化该类别的每组照片数分布。相同类别、相同组大小形成一个分层，其各集合配额限定在`floor(目标组数)-1`至`ceil(目标组数)+1`之间，并截断到合法数量范围，避免某一大分层集中到一个集合。第二阶段允许的相对求解间隙为1e-4，实际值逐客户端写入manifest，其余阶段要求最优解。

求出各分层数量后按`SHA256(seed:group_id)`排序分配实际成员。seed固定为0，与模型训练seed独立；成员清单是实验依据，换软件版本后不得静默重建。

| 客户端 | v1组数：train / validation / test | v2组数：train / validation / test | v2平均每组照片数：train / validation / test |
|---|---|---|---|
| C0 | 2194 / 494 / 884 | 2500 / 357 / 715 | 3.462 / 3.462 / 3.459 |
| C1 | 2762 / 394 / 789 | 2762 / 394 / 789 | 1.000 / 1.000 / 1.000 |
| C2 | 1074 / 298 / 314 | 1180 / 169 / 337 | 1.985 / 1.982 / 1.985 |
| C3 | 1020 / 226 / 306 | 1086 / 155 / 311 | 1.456 / 1.458 / 1.453 |
| C4 | 570 / 67 / 164 | 561 / 80 / 160 | 1.021 / 1.025 / 1.025 |
| C5 | 149 / 44 / 85 | 194 / 28 / 56 | 1.577 / 1.571 / 1.554 |

例如C5原来各集合平均每组照片数为2.054/1.000/1.024，v2中为1.577/1.571/1.554；只有一张照片的组占比分别为56.19%/57.14%/55.36%，缓解了v1多照片病灶集中于训练集的现象。这表示划分代表性改善，不代表已经测得模型性能提高。

类别覆盖规则：只有1个独立组时放入train；2组时分别放入train/test；至少3组时保证三个集合都有该类别。本数据存在三处“两组”例外，因此validation缺少C1的BCC、C3的VASC、C5的DF；这不改变原客户端原本缺少的类别。逐客户端、逐集合的8类支持数写入`manifest.json`，评价时按项目既定缺类指标规则处理。

## 文件与实验入口

当前目录：`dataset/fed-isic2019/splits/lesion_70_10_20_seed0_v2/`；旧版`lesion_70_10_20_seed0_v1/`保留。

- `assignments.csv`：23,170张正式图像的客户端、类别、病灶、关联组、哈希和新划分。
- `inventory.csv`：全部23,247条原始记录，包括`retained / excluded / deduplicated`状态、原因和重复图像代表ID。
- `excluded.csv`：77条排除或去重记录；按`status`区分30张组排除和47张重复副本。
- `client_0/`至`client_5/`：每客户端的`train.csv`、`validation.csv`、`test.csv`。
- `manifest.json`：来源及文件SHA256、规则、seed、实际数量、类别支持、每类组数、组大小直方图和求解器版本。
- `verification.json`：真实加载器六折隔离、成员完整性和原始文件哈希复核结果。
- `balance_comparison.json`、`balance_comparison.csv`：v1/v2各客户端的图像数、组数、组大小分布、类别比例偏差与成员变化。

v2正式清单SHA256：`30bf73e006a0d7302f1023d3c19e873d09357630cd58ea07748cb0245606d9e1`。

每次训练先校验源文件与清单。`fed_isic2019`的可见客户端使用各自train/validation/test；留出客户端的全部保留图像（其三个集合的并集）只用于U。训练seed不会改变成员清单。已移除闲置的汇总训练集接口及辅助预训练流程；各客户端仍使用原固定成员清单。

协议名称与成员SHA256进入checkpoint指纹；v1 checkpoint不能用于v2续训。队列对已完成结果的复用也重新检查当前数据身份。默认结果目录为`CLIP_v3/ISIC_lesion_70_10_20_v2/`；本次只准备数据并更新入口，未启动GPU训练。六客户端与未见医院评价的区别及文献依据见[客户端协议说明](ISIC2019_CLIENT_PROTOCOL.md)。

```bash
# 复核现有清单和原始文件（不重新划分）
python tools/clip/prepare_isic2019_split.py --root dataset/fed-isic2019 --verify-only

# 从原始文件重新生成到另一个新目录；已有正式清单不会被覆盖
python tools/clip/prepare_isic2019_split.py --root dataset/fed-isic2019 \
  --output /tmp/isic_split_reproduction --seed 0 --workers 4

# 只查看训练启动命令，不启动训练
CLIP_PLAN_ONLY=1 bash run_biomedclip_benchmark.sh 0 fedavg 0
```

准备工具需要NumPy、pandas、PyArrow、Pillow及带`milp`的SciPy（>=1.9）。图像、模型预处理和优化器配置未因本次划分改变。
