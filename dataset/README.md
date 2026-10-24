# 当前实验数据

当前只保留以下三组实验；数据与固定划分统一存放在`dataset/`，处理和校验代码位于`datautil/`、`tools/`。

Git只收录说明、来源与校验信息、CLIP/SAM划分CSV，以及VLM留一配置和排除审计。
原始图像、数组、Parquet、下载压缩包和VLM完整问答清单由根目录 `.gitignore` 排除，文件仍保留在本地。
VLM的 `manifest.json` 记录完整问答文件的校验值；新环境须准备对应数据后再运行训练。
可用 `tools/vlm/prepare_vlm_data.py --rebuild --output <新目录>` 从本地来源数据生成完整清单，
训练时通过 `--split_dir <新目录>` 指定该目录。

| 实验 | 数据目录 | 活动划分 | 数量：训练 / 验证 / 测试 |
|---|---|---|---|
| CLIP八分类 | `fed-isic2019/` | `splits/lesion_70_10_20_seed0_v2/` | 16,219 / 2,317 / 4,634张；合计23,170张、6客户端 |
| SAM细胞核二值分割 | `SAM-Nuclei/` | `splits/mixed_group_70_10_20_seed0_v2/` | 623 / 89 / 175张；合计887张、7客户端 |
| VLM医学问答 | `VLM/` | `splits/70_10_20_seed0_no_binary_conflicts_nonempty_v3/` | 40,014 / 5,719 / 11,439条QA；合计57,172条、4数据集客户端 |

SAM原始1024图像/256二值掩码数组位于`/public/xingyuezhao/research/icml/list/Nuclei_1024`。
客户端6为MoNuSeg，原始发布目录和既有清单使用历史名称`MoNuSAC2018`；保留该存储键以维持图像定位和已有划分。

VLM包含SLAKE-EN、VQA-RAD、VQA-Med 2019、PathVQA，按数据集留一。
完整清单保存用户指定数量；逐折源端仍执行清单已有的跨库重叠排除，U使用留出库全部保留记录。
SLAKE的原始双语标注仅作为来源文件保留，实验只加载英文问答。
v3清单剔除空答案QA `SLAKE-EN:train:001622`，保留原始标注及旧版清单供溯源；其余划分不变。

校验命令：

```bash
python tools/clip/prepare_isic2019_split.py --help
python tools/sam/prepare_nuclei_split.py --help
python tools/sam/verify_sam_labels.py
python tools/vlm/prepare_vlm_data.py
```

根目录旧`data/`、眼底数据、VQA-Med 2020和未采用的划分版本已清理。
退出的处理代码、启动器和专属测试留存于`archive/retired_datasets_20261023/`，不属于活动入口。
清理记录位于`docs/audits/dataset_cleanup_20261023/`；既有实验结果和权重不在本次数据清理范围内。

PerAda依赖未列入当前范围的CIFAR-10公共蒸馏输入，因此其加载器已归档，算法源码保留但自动训练暂禁用；其他方法照常使用上述数据。
