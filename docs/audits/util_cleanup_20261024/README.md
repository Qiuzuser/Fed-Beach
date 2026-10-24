# util历史文件清理（2026-10-24）

检查了util全部37个功能模块的静态导入、动态模块路径、符号引用、源码清单及目录内缓存。
只有`util/clip/legacy_config.py`既无运行调用，也无测试调用，已删除；其孤立字节码缓存一并清理。
该文件包含旧图像分类数据集配置及未使用的随机种子初始化函数，当前实验使用各模型的protocol模块。

- [删除前路径、大小及SHA256](removed_modules.json)
- [清理的缓存](removed_caches.json)
- [全部模块的运行/测试调用关系](dependency_audit.json)

仍在使用的历史模块保留。例如：

| 模块 | 实际调用 |
|---|---|
| `clip/efficiency.py`、`evaluation.py`、`recording.py` | 历史ISIC入口、配置复核与结果记录 |
| `clip/model_selection.py`、`training.py`、`image_transforms.py` | 保留的CLIP算法实现 |
| `clip/methods.py` | 算法注册、结果汇总与旧实验复核 |
| `vlm/legacy.py`、`evaluation.py`、`legacy_reporting.py` | 旧批次检查、FedSA匹配配方及FP32/BF16对照工具 |
| `vlm/fp32_sgd.py` | FedSA历史优化实现及精度对照 |
| `vlm/training.py` | 当前EM评价的规范化/匹配函数，以及保留的旧算法训练辅助 |
| `common/prompt_schedule.py` | CLIP/VLM的PromptFL历史实现 |

其余模块均有当前代码或保留工具调用。此次清理限定为无用文件，没有退役这些仍可调用的工具链。
目录结构测试已纳入明确的删除记录；历史迁移审计保持原样，便于追溯。

验证：目录结构、源码引用、四类VLM独立快照加载和旧报告解析共7项检查通过，见[测试记录](tests.txt)。
保留的41个Python文件（含包初始化文件）与清理前SHA256逐项一致，见[校验记录](verification.json)。
本次未启动训练。
