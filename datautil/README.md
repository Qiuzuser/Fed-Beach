# 数据加载与划分模块

按 `clip / sam / vlm / common` 分类，与 `util/` 和 `tools/` 的分工一致。

```text
datautil/
├── __init__.py
├── clip/
│   ├── __init__.py
│   ├── clip_unified.py       # 当前双骨干ISIC数据加载、增强与采样
│   ├── isic_split.py         # 固定ISIC六客户端划分与校验
│   └── prepare_data.py       # ISIC历史加载兼容
├── sam/
│   ├── __init__.py
│   ├── nuclei_sam.py         # Nuclei图像、二值掩码与DataLoader
│   ├── nuclei_split.py       # Nuclei七客户端固定划分与校验
│   └── sam_tasks.py          # SAM/MedSAM数据与模型元信息
├── vlm/
│   ├── __init__.py
│   ├── vlm_unified.py        # 当前VLM数据加载、语言与采样
│   ├── vlm_split.py          # 四来源留一、固定清单与重叠排除
│   └── prepare_data_vlm.py   # VLM历史加载兼容
└── common/
    ├── __init__.py
    └── split_common.py       # 共用分组划分、文件校验与读写
```

CLIP使用Fed-ISIC2019；SAM使用Nuclei_1024；VLM使用SLAKE-EN、VQA-RAD、
VQA-Med 2019和PathVQA。固定划分与来源清单放在 `dataset/`，
数据准备的命令行入口放在 `tools/`。

新增调用使用完整包路径，例如：

```python
from datautil.clip.clip_unified import load_frame, make_loaders
from datautil.sam.nuclei_sam import get_nuclei_loaders
from datautil.vlm.vlm_unified import load_data, loader
from datautil.common.split_common import sha256_file
```

各包的 `__init__.py` 不自动加载模型依赖；SAM与VLM共用的划分辅助函数归入 `common/`。
历史兼容加载器在对应模型目录中保留，原扁平路径不再提供转发文件。
`clip/prepare_data.py` 仍服务于历史ISIC入口、模型类别定义与结果记录；
`vlm/prepare_data_vlm.py` 仍服务于历史VLM精度对照工具。

进一步追踪调用链后，已删除没有入口调用的辅助预训练流程、旧随机分区模块及其汇总训练集接口。
本目录现保留10个业务模块。清理依据和验证见
[遗留代码清理记录](../docs/audits/datautil_cleanup_20261024/README.md)。

目录迁移同步更新导入、根路径、测试和源码快照清单；固定数据成员、标签、增强与随机数规则保持一致。
已有实验结果及队列代码快照保留原内容。迁移与验证记录见
[数据模块迁移记录](../docs/audits/datautil_layout_20261024/README.md)。
