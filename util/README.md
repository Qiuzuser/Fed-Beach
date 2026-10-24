# 实验辅助代码

`util`按模型分为`clip / sam / vlm`，跨模型共用逻辑放入`common`。
训练入口为根目录的`main_clip.py`、`main_sam.py`、`main_vlm.py`；模型结构和算法主体仍由`network/`、`alg/`组织。

```text
util/
├── clip/
│   ├── protocol.py              # 双骨干ISIC配方、方法表、初始化与源码身份
│   ├── metrics.py               # BACC及G/P/U评估
│   ├── federated_efficiency.py  # 当前CLIP通信、参数、显存与时间统计
│   ├── fedspu.py                # CLIP活动参数同步和优化辅助
│   ├── fedmedclip_codec.py      # FedMedCLIP通信编码
│   ├── image_transforms.py      # CLIP图像增强辅助
│   └── ...                     # 方法注册、记录、旧训练/评估兼容工具
├── sam/
│   ├── protocol.py              # SAM/MedSAM各范式配方与选模规则
│   ├── metrics.py               # 分割损失、Dice与评估
│   ├── efficiency.py           # 参数、通信量、显存与时间统计
│   ├── masked_adam.py          # FedSPU逐坐标优化状态
│   └── fixed_mask_adam.py      # GPS固定掩码优化状态
├── vlm/
│   ├── registry.py             # 13方法与模型/训练器选择
│   ├── queue.py                # 内部任务队列、学习率选择与恢复
│   ├── protocol.py             # 公共精度、数据、解码及Full FT/LoRA配方
│   ├── prompt_protocol.py      # Prompt配方
│   ├── adapter_protocol.py     # Adapter配方
│   ├── selective_protocol.py   # Selective配方
│   ├── metrics.py              # Normalized EM、All/Open/Closed及预测JSONL
│   ├── fedspu.py               # 原始活动坐标FP32梯度/Adam工作区
│   ├── selective_optimization.py
│   ├── legacy.py               # 历史工具内部兼容，无CLI
│   └── ...                     # 历史训练、评价、报告和FP32 SGD辅助
└── common/
    ├── benchmark_protocol.py   # 严格最佳保存与独立早停参考计数
    ├── generalization_adjustment.py  # GA动态聚合权重
    ├── layer_selection.py      # 联合选层求解
    ├── prompt_schedule.py      # 共享Prompt学习率日程辅助
    └── randomness.py           # 保留现有两种确定性种子计算规则
```

分类按实际依赖确定。CLIP专用FedSPU工作区、SAM专用掩码Adam及VLM专用优化辅助分别归所属模型；
`common`模块不反向导入模型专用工具。当前新增依赖使用完整包路径，例如：

```python
from util.common.benchmark_protocol import update_selection
from util.clip.metrics import evaluate
from util.sam.protocol import training_metadata
from util.vlm.registry import protocol_for
```

迁移涉及36个既有模块，原扁平模块文件已移走，不保留旧路径转发文件。
独立拆出的`common/randomness.py`保留两套原有计算：CLIP及历史VQA数据使用JSON序列化，原生VLM使用tuple repr。
两种结果保持原值，避免目录整理改变初始化、采样或训练顺序。
无运行代码或测试调用的旧图像分类配置已清理；当前实验配方使用各模型的`protocol.py`。

CLIP固定文本只有 `clip/protocol.py::TEMPLATE` 一处定义，值为
`This is a dermoscopic image of {class_name}.`。
历史模型选择、特征缓存与配置记录也读取此定义；Prompt学习分支和冻结参考分支分别记录实际模板。
缓存键和续训指纹均包含固定模板身份，防止混入旧模板的类别token或教师特征。
旧照片模板及TRIP教师模板集成清单已移除，详见[清理与验证记录](../docs/audits/clip_text_templates_20261024/README.md)。

历史辅助模块按调用关系保留：CLIP旧训练/记录工具仍由历史ISIC入口和结果复核使用；
VLM的`legacy.py`、`evaluation.py`、`legacy_reporting.py`、`fp32_sgd.py`仍支持历史精度对照工具。
`vlm/training.py`还提供当前EM评价使用的答案规范化和匹配函数。
本轮删除清单及逐模块调用关系见[清理记录](../docs/audits/util_cleanup_20261024/README.md)。

CLIP与SAM使用非量化FP32、关闭AMP/TF32；VLM保持非量化BF16计算及FP32可训练主参数、梯度和优化器状态。
公共选模保留“任何严格新高保存best；超过stop_ref+0.001才清零早停计数”的独立规则。
方法特有的私有状态、聚合、选层和优化器生命周期由原实现负责。

各模型源码清单和项目根路径计算已适配新目录；后续源码快照与检查点记录新路径的实现指纹。
迁移前后78组默认实验配方、两套种子规则、导入路径与回归检查记录见
[迁移审计](../docs/audits/util_layout_20261024/README.md)。
