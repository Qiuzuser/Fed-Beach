# 网络模块组织

模型实现按体系划分，文件名保持不变；联邦训练与聚合逻辑仍位于 `alg/`。

```text
network/
├── SAM/                  # SAM / MedSAM 及四类微调模块
│   ├── sam_seg.py        # 共用模型与输入归一化
│   ├── sam_*.py          # LoRA、Prompt、Adapter、Selective
│   └── segment_anything/ # SAM骨干实现与原许可证
├── CLIP/                 # CLIP / BiomedCLIP模型与专用模块
│   ├── models.py
│   ├── clip_ast.py
│   ├── fedmedclip_mlp.py
│   └── trip.py
├── VLM/                  # LLaVA / Mistral模型与微调模块
│   ├── llava_med.py
│   └── *_vlm.py
└── common/               # 跨模型体系复用组件
    ├── lora.py
    ├── pego.py
    └── trip_routing.py
```

共享LoRA基础层供CLIP/SAM使用；PEGO基础组件供CLIP/VLM使用；TRIP路由供三个体系使用。
本次保留共享文件已有的注入辅助函数，以保持实现迁移范围清晰。
包的 `__init__.py` 不主动加载模型，因此导入SAM不会要求安装CLIP或LLaVA的可选依赖。

CLIP固定分类文本和冻结参考文本统一读取 `util/clip/protocol.py::TEMPLATE`：
`This is a dermoscopic image of {class_name}.`。
统一入口及仍有调用的历史CLIP模型都使用这个定义；Prompt方法的可学习context、专家及路由保持各自规则。
旧通用照片模板、方法专属固定文本覆盖项和TRIP的旧教师模板集成已清理。
模板身份写入历史入口的续训指纹，旧文本实验不能自动续训为新文本实验。
详见[模板清理记录](../docs/audits/clip_text_templates_20261024/README.md)。

当前VLM实验使用 `network/VLM/unified.py` 和 `util/vlm/protocol.py` 的官方对话模板与短答指令。
`network/VLM/llava_med.py` 仍被历史精度对照工具调用，作为旧配方兼容模块保留。
SAM的点、框和视觉提示属于分割方法组件。

新代码使用以下导入方式，测试mock和动态加载路径也使用相同包名：

```python
from network.SAM import sam_seg
from network.SAM.sam_adapter import inject_sam_adapter
from network.CLIP.models import BiomedCLIPLoRAClassifier
from network.VLM.llava_med import build_llava_med
from network.common.lora import LoRALinear
```

迁移只调整模块位置与引用，没有改变模块内部参数名称、数学计算或训练配方。
项目checkpoint保存参数/训练状态，迁移前后使用相同的state_dict键；
迁移前保存的SAM、CLIP、VLM参数与优化器状态已用于加载及下一步更新对照，
另核对SAM联邦私有参数、动态掩码与Adam状态的跨迁移续训。

历史 `result/` 代码快照、`archive/` 和已有审计记录保持其当时的路径与校验值。
旧路径到新路径的映射及验证记录见
[迁移记录](../docs/audits/network_layout_migration_20261023.json)。
