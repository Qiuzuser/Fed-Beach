# VLM旧方法归档（2026-09-25）

按用户确定的“FedAvg全参数 + 四种范式各三种方法”，VLM活动方法收敛至13种，见[当前方法表](../../docs/VLM_METHODS.md)。

`alg/`保留7个退出清单的算法原文件：Zero-shot、FFA-LoRA、FedPepTAO、LLM-Adapter、BitFit、旧FedSelect和Surgical FT。`network/llava_med.py`是清理前的完整模型快照，包含原有Q/V-only LoRA、Prefix KV、通用Adapter和旧选层分支，供人工追溯。

文件原路径、归档路径及SHA256见[manifest.json](manifest.json)。算法文件内容保持原样，模型快照包含清理开始时已经存在的本地修改。没有归档或删除任何数据、权重、实验结果，也没有变更CLIP方法。

这些文件不再是支持的实验入口；不要将archive加入PYTHONPATH。若需恢复旧实验，应在独立检出目录中结合对应历史版本、模型快照及原参数配置恢复，不能只复制一个算法文件就认为依赖齐全。默认pytest、unittest及启动器扫描排除本目录。
