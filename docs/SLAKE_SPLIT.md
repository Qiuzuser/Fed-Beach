> 历史六客户端协议已退出活动入口；当前使用四数据集留一，见 [VLM数据说明](../dataset/VLM/README.md)。原处理代码保留于 archive/retired_datasets_20261023/。

# SLAKE 图像级双语划分

当前协议：`slake_image_disjoint_en_anchor_v1`。

保留原有六客户端的部位/模态规则，使用项目锁定的 `BoKelvin/SLAKE`
版本 `a9083ce6c34ac3ffb17671a605962924d8a8f9e9`。以该版本**英文记录的图像归属**
为锚点，将同图全部中文和英文问答统一分配到相同集合。
这是本项目公开记录的双语划分修正，不声称原始双语 JSON 未经修改。

## 修正依据

锁定版本中，英文自身、中文自身的 train/validation/test 图像集合各自互斥，
但两种语言的图像分配不一致。沿用六客户端规则并合并两种语言后：

| 原始集合 | 相同图像数量 |
|---|---:|
| train / validation | 130 |
| train / test | 142 |
| validation / test | 25 |

同名图像的 `img_id` 一致，已检查所有记录的部位/模态元数据一致性。
这不是完全相同的同语言问答重复，而是跨语言共享图像。

英文图像归属覆盖全部642张图，分别为450/96/96张，因此不需要重新随机抽样。
所有英文记录保持原集合；共3236条中文记录重新归属，问题、答案及其他标注不改动。
构建规则不使用答案、验证成绩、训练 seed 或 VQA-RAD。两个语言版本不再跨集合。

## 六客户端实际数据量

| 客户端 | train 图像 / QA | validation 图像 / QA | test 图像 / QA |
|---|---:|---:|---:|
| C0 Chest X-Ray | 122 / 2820 | 27 / 673 | 30 / 721 |
| C1 Abdomen CT | 92 / 2534 | 19 / 495 | 22 / 586 |
| C2 Neuro MRI | 97 / 1709 | 21 / 366 | 22 / 389 |
| C3 Chest CT | 51 / 1016 | 10 / 198 | 6 / 119 |
| C4 Abdomen-Pelvic | 57 / 903 | 12 / 181 | 9 / 139 |
| C5 Head-Neck CT | 28 / 753 | 7 / 190 | 6 / 157 |
| **合计** | **447 / 9735** | **96 / 2103** | **95 / 2111** |

QA 数包含中英文，图像数为独立 ID/路径数量，二者不能混用。
六客户端共638张图、13949条问答。沿用现有规则排除 `Lung + MRI` 的4张图、
79条问答（英文40、中文39）；这4张图在锚点划分中为3张 train、1张 test。
排除项仍完整保存在原始标注、图像清单和 manifest 中，可追溯，不静默丢弃。
C4 仍是腹部 MRI/盆腔 CT 混合客户端。

修正后的三个集合两两图像交集均为0；每个图像只属于一个客户端。
C3、C5 的测试集各只有6张图，指标的独立样本量应据此解释。
此检查针对图像 ID/路径，不代表已完成患者级隔离或图像像素重复检测。

## 固定产物与复现

产物目录：[data/splits/slake_image_disjoint_en_anchor_v1](../data/splits/slake_image_disjoint_en_anchor_v1/)

- `manifest.json`：图像/客户端/集合归属、统计和标注校验值。
- `images.csv`：包含排除项的完整642张图像清单。
- `clients/client_{0..5}_{train,validation,test}.csv`：18份逐客户端 QA 索引，保留原始集合。
- `source/*.json`：锁定版本原始标注；未下载/复制图像。
- `source_provenance.json`：来源版本和原始文件 SHA256。
- `README.md`：自动生成的统计与检查结果。

划分指纹：`f285ad8e95303c3dc6ac17687c91c37d9cef4231d5e72aa8f390067742016082`。

```bash
# 仅下载约4.2MB原始标注并重新生成相同划分；重复运行内容保持一致。
python tools/prepare_slake_image_split.py --download-annotations

# 或从现有原始 JSON 构建；输出目录若有不同划分会拒绝覆盖。
python tools/prepare_slake_image_split.py --source-root /path/to/SLAKE

# CPU 校验，不运行模型训练。
python -m unittest tests.test_slake_split -v
```

## 训练接入与历史结果

`fed_slake_vlm` 默认读取上述固定 manifest，再对已有原始 JSON 或 Arrow 标注
执行图像级重组，不改写下载的源文件。标注内容/图像身份/划分指纹不匹配时会报错，
不会自动重新分配或回退旧划分。`--slake_split_manifest` 可显式指定同协议的清单。

训练配置、结果文本和 checkpoint 记录划分协议及指纹。新旧数据划分不能互相续训；
新协议也拒绝覆盖同名前缀的旧结果。请为所有正式方法使用新的输出目录，例如：

```bash
# 当前原生统一配方；仅打印计划。完整用法见VLM_LAUNCHERS.md
bash run_llava_med_benchmark.sh 0 fedavglora_vlm all --plan_only
```

上述是运行示例，本次仅构建划分与数据加载校验，未启动训练。
VQA-RAD 仍按既定协议仅用于外部 U 评估，不参与划分生成、训练或选模。
