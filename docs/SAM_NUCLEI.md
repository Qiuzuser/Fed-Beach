# Nuclei 七域与 SAM / MedSAM 实验入口

## 划分依据

随机分配与患者分组可以同时使用：先定义不可拆分的患者/切片组，再以固定种子分配组。
7:1:2 是本项目的统一比例，不是下面各论文都采用的原始比例。

| 来源 | 文献或官方实现的划分单位 | 本项目处理 |
|---|---|---|
| [FedFMS, MICCAI 2024](https://papers.miccai.org/miccai-2024/paper/0366_paper.pdf)，§2.3、Fig.2(c)、§3.1；[官方二维划分代码](https://github.com/LIU-YUXI/FedFMS/blob/main/divide_val.py) | 七域留一；可见域训练/验证9:1。二维脚本列有Nuclei配置，使用 `random.sample` 抽取10%的图像，seed=0 | 沿用七域组成；PanNuke使用图像级随机分配，比例按本项目改为7:1:2 |
| [MoNuSAC2020, TMI 2021](https://pure.rug.nl/ws/files/203794746/MoNuSAC2020_A_Multi_Organ_Nuclei_Segmentation_and_Classification_Challenge.pdf)，§II.A–B | 训练来自46位患者，测试来自不重叠的25位患者 | 本地208张来自46个TCGA患者编号，按患者分组后重新分配；不声称复现官方完整训练/测试集 |
| [TNBC 作者代码 DataGen2.SortPatients](https://github.com/PeterJackNaylor/DRFNS/blob/master/src_RealData/Data/DataGen2.py) | 随机选取患者形成测试集，患者其余图像随同归组 | 按11个 Slide_01–11 患者/切片组整体分配 |
| [PanNuke 原论文](https://arxiv.org/html/2003.10778v1)，§II.B；[官方预划分说明](https://warwick.ac.uk/fac/cross_fac/tia/data/pannuke/) | 预提取patch，按组织/类别平衡构造随机fold；公开协议按patch组织，不要求自行重建患者划分 | 四个组织客户端使用固定seed的图像级随机分配，不额外按前景面积分层 |
| [CellViT, Medical Image Analysis 2024](https://arxiv.org/html/2306.15350v2)，§4.1–4.2 | 沿用PanNuke官方预划分开展交叉验证 | 支持以公开patch协议作为基准；本项目7:1:2是联邦评价适配，不声称与其官方fold成员完全相同 |

TCGA 的 `TCGA-XX-YYYY` 取自[官方 participant barcode 定义](https://docs.gdc.cancer.gov/Encyclopedia/pages/TCGA_Barcode/)，不按相邻文件编号臆测患者。
TNBC 已核对作者[原始归档](https://zenodo.org/records/1175282)：25,279,869 bytes，
MD5 `fe14b0936673ab70c38475f89db78553`，图像按 `Slide_01` 到 `Slide_11` 组织。
`MoNuSAC2018` 是继承的目录名称，来源预处理脚本与 FedFMS 论文将其标作 MoNuSeg。

## 固定清单

数据根目录：`/public/xingyuezhao/research/icml/list/Nuclei_1024`。
正式入口读取 [manifest.json](../dataset/SAM-Nuclei/splits/mixed_group_70_10_20_seed0_v2/manifest.json)，
不读取原有的样本级五折 train/test 归属。

| ID | 客户端 | Train | Validation | Test | 总计 | 分组单位 |
|---|---|---:|---:|---:|---:|---|
| 0 | PanNuke2Adrenal_gland | 104 | 15 | 29 | 148 | 图像，患者未知 |
| 1 | PanNuke2Esophagus | 90 | 13 | 25 | 128 | 图像，患者未知 |
| 2 | PanNuke3Bile-duct | 111 | 16 | 31 | 158 | 图像，患者未知 |
| 3 | PanNuke3Uterus | 114 | 16 | 33 | 163 | 图像，患者未知 |
| 4 | MoNuSAC2020 | 146 | 21 | 41 | 208 | TCGA患者：32/5/9组 |
| 5 | TNBC | 35 | 5 | 10 | 50 | 患者/切片：7/1/3组 |
| 6 | MoNuSeg（目录 MoNuSAC2018） | 23 | 3 | 6 | 32 | TCGA患者：23/3/6组 |
| 合计 | | 623 | 89 | 175 | 887 | |

各客户端以图像数接近70%/10%/20%为目标，整数余数优先train、validation、test；
组不可拆分，若精确图像总数不可行则允许偏差并记录。此次七域均满足按该规则取整后的总数。
PanNuke四域将文件名排序，按官方脚本的单位以 `random.Random(0).sample` 抽取验证图像，
再从余下图像随机抽取测试集；没有前景面积分层或掩码驱动的配额。9张空掩码均保留，
随机分配到胆管域的train/validation/test为5/0/4。
MoNuSAC、MoNuSeg及TNBC保持v1已经固定的整组成员；v2只调整四个PanNuke域的图像归属。
v1清单保留供历史核查，默认入口切换到v2；数据身份检查禁止把两个版本的结果混在同一目录。

清单记录全部图像和标签文件SHA256、实际FP32输入像素SHA256、大小和mtime。
全量准备时未发现跨域完全重复图像或已知患者编号交叉。训练加载时检查清单校验值、
源文件成员与大小/mtime，并对变更文件重算哈希；完整复核使用 `--verify`。

每折六个可见域只用自己的train训练、validation选模、test计算G/P；
留出域的全部图像用于U，包括其清单中三个集合，但不创建该域训练客户端。
两个骨干及所有方法复用同一清单。七个域代表组织/数据来源，不等同于七家医院。

PanNuke图像级随机划分有直接的公开协议和代码依据，可用于本项目正式基准；患者身份缺失
作为协议边界记录，`patient_disjoint=false`，不作为额外阻止运行的门槛。
已知患者分组隔离覆盖MoNuSAC、MoNuSeg、TNBC；不扩展为全库患者独立的声明。

小客户端规模也有直接先例：FedFMS Fig.2(c)列出的TNBC和MoNuSeg分别为50和32张；
本地原始Nuclei包内train/validation分别为45/5与29/3。
当前7:1:2保留5张和3张验证图像，与该参考流程的验证图像规模一致。
TNBC验证集中只有1个患者组是本项目整组分配的结果，不能说FedFMS也使用了相同患者数。
因此保留这两个小客户端，按对应方向的可见validation宏平均选模，并报告每域样本数。

## 双骨干和训练入口

- `--dataset nuclei` 自动选择七域、单通道前景和 `Conv2d(4,1,1,bias=True)` 的5参数任务头。
- `--backbone sam` 默认使用原版 `sam_vit_b_01ec64.pth`。
- `--backbone medsam` 默认使用 `checkpoints/medsam_vit_b.pth`；权重来自MedSAM作者README链接的Google Drive。
- 两模型均为ViT-B、FP32，禁用AMP/TF32；零外部提示，冻结原Prompt Encoder及无分割梯度的IoU预测头。
- Nuclei默认 `input_normalization=native`：SAM使用官方mean/std；MedSAM使用官方逐图min-max。
  标准化在模型中执行一次，公共蒸馏输入、TRIP教师与学生也遵循同一路径。加载器不把PanNuke float64图像先截断成uint8。
- 两骨干共用相同任务头初始化规则、数据顺序、标签、评价和选模；分别报告结果，不跨骨干聚合权重。
- 当前默认 `--recipe unified`：全部SAM方法使用公共BCE(pos_weight=2)；LoRA和Prompt各三种方法统一Adam 1e-4，
  客户端状态跨轮保留，无调度或裁剪。规范分别见 [LoRA](SAM_UNIFIED_LORA.md) 和 [Prompt](SAM_UNIFIED_PROMPT.md)。
- Nuclei入口默认batch=4、每客户端每轮1 epoch、最多200轮、每轮验证、patience=40、至少50轮；
  min_delta=0.001只控制早停计数，X_val严格新高保存最佳；每10轮保存last，结束时补存。
- 评价为单通道逐图Dice（logit>0），G/P按可见域宏平均，U为留出域，O=(G+P+U)/3。
  G/U方法按G_val选模，P方法按P_val选模，X_val记录实际选择分数；balanced_val另记G/P平均。
- 这是无外部提示的医学任务适配；不声称复现MedSAM原论文的框提示评估成绩。

结果分开保存：`result/SAM/nuclei_70_10_20/sam_unified_v1/{sam,medsam}/<method>/`。
checkpoint、结果和评估日志记录骨干、权重SHA256、标准化及清单SHA256；恢复和汇总拒绝混用。
当前shell入口只使用Nuclei七域。

仅打印任务计划（不会训练）：

```bash
SAM_PLAN_ONLY=1 bash run_sam_benchmark.sh 0,1 fedavglora_sam all
SAM_PLAN_ONLY=1 bash run_medsam_benchmark.sh 2,3 fedavglora_sam all
```

上述命令各给出单骨干7折，合计14个任务。方法参数`all`指当前unified矩阵中的13种方法，
每个入口91项、合计182项；`FedSAv2`作为明确命名的额外版本单独调用。
unified的Selective名单为Late FT、FedSPU、GPS；旧FedCAC/FedOMG可显式调用。
两个统一入口使用第二参数`selective`分别生成21项计划；GPS选参和成本记录见
[FedAvg+GPS–SAM](SAM_FedAvg_GPS.md)。

仅验证数据和权重身份（不会训练）：

```bash
python main_sam.py --dataset nuclei --backbone medsam --unseen_client_id 6 --validate_only --device cpu
```

正式运行命令示例（本次未执行正式训练）：

```bash
bash run_sam_benchmark.sh 0,1 fedavglora_sam all
bash run_medsam_benchmark.sh 2,3 fedavglora_sam all
```

骨干由脚本名称固定；`SAM_SPLIT_DIR`、`SAM_DATA_ROOT`、
`SAM_CHECKPOINT`、`MEDSAM_CHECKPOINT`、`SAM_SAVE_DIR` 可覆盖路径。
启动器先检查当前入口对应的骨干权重及清单，再启动训练；同一GPU串行处理任务。
完整方法选择与参数见[统一启动入口](SAM_METHODS.md)。

复核与复现清单：

```bash
python tools/sam/prepare_nuclei_split.py --verify
python tools/sam/prepare_nuclei_split.py --output /tmp/nuclei_split_reproduction
```

每个骨干分别汇总：

```bash
python tools/sam/summarize_sam.py --dataset nuclei --save_dir result/SAM/nuclei_70_10_20/sam_unified_v1/medsam --title 'Nuclei MedSAM' --print
```

## 权重校验值

| 权重 | SHA256 |
|---|---|
| SAM ViT-B | `ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912` |
| 原版 MedSAM ViT-B | `34b34b78c1d18cb8c6bf84cf9c00e135d6d6c965699f3c0e31ef1bc9dcb5be74` |

MedSAM下载源：`https://drive.google.com/uc?id=1UAmWL88roYR7wKlnApw5Bcuzf2iQgk6_`。
文件格式为原版SAM state_dict（314个张量），与本地SAM模型严格加载兼容。

## 验证

入口接入时的CPU回归：原SAM测试141项、新Nuclei及已有Fundus划分测试28项通过。
覆盖七折隔离、整组划分、单通道指标、双骨干训练/恢复、结果混用拒绝、计划生成与原始浮点图像保留。
真实GPU：SAM和MedSAM各完成一轮LoRA短流程（六个源客户端、batch4、每集合最多8张），
训练/聚合/验证/测试/最佳和last保存均完成，峰值各约29.21 GiB；仅为功能验证，不是正式成绩。
以上GPU验证对应v1清单，审计摘要见 [nuclei_entry_validation_20261022.json](audits/nuclei_entry_validation_20261022.json)。
v2仅改变PanNuke图像分配；重新验证七域清单、双骨干加载身份、9项接入测试及图像划分与前景标签无关的性质，
见 [nuclei_random_v2_validation_20261022.json](audits/nuclei_random_v2_validation_20261022.json)。正式实验尚未启动。
