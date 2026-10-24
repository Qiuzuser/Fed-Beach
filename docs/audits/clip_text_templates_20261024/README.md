# CLIP文字模板清理（2026-10-24）

检查范围为 `network/` 和 `util/`。固定分类文本、冻结参考文本统一读取
[`util/clip/protocol.py::TEMPLATE`](../../../util/clip/protocol.py)：

```text
This is a dermoscopic image of {class_name}.
```

当前 `main_clip.py` 的 BiomedCLIP / OpenAI CLIP 路径此前已采用该模板；
本次处理仍被历史入口调用的实现及其记录代码。

## 清理内容

- `network/CLIP/models.py`、`clip_ast.py`：固定分类分支改读公共定义，移除方法专属模板覆盖项。
- `network/CLIP/trip.py`：删除60条旧教师模板及其特征集成分支，改用单一公共冻结参考文本。
- 历史FedPGP：冻结参考分支改用公共文本及独立的token IDs、attention mask；清理旧的占位词参考缓冲。可学习提示与私有U/V的构造和聚合规则继续保留。
- `util/clip/model_selection.py`：类别token与冻结特征缓存统一使用公共模板，缓存键包含模板；删除无须保留的模板覆盖参数。
- `util/clip/recording.py`：记录固定分类文本、可学习提示和冻结参考分支的实际模板。
- `util/clip/evaluation.py`：模板加入实验配置指纹。缺少该字段或模板不同的旧检查点，在恢复模型和优化器前被拒绝；相同配置仍可正常续训。
- 更新相关说明文档，原始论文模板的说明明确标记为历史依据。

未删除仍有调用的模型文件。VLM的 `network/VLM/llava_med.py` 仍支持历史精度对照工具，
其旧配方保留；当前VLM入口使用 `network/VLM/unified.py` 的官方对话模板及统一短答指令。
SAM的点、框、视觉提示属于分割方法组件。历史结果、检查点及归档源码保持原内容。

## 验证

完整CLIP回归共181项：178项通过、3项跳过、0项失败（95.046秒）。
跳过项为需要显式启用 `CLIP_AST_REAL_SMOKE=1` 的真实BiomedCLIP CUDA检查。

验证包含冻结参考编码与掩码、标签切换、Prompt梯度、私有状态、聚合、断点恢复，
以及当前双骨干四类微调框架的既有回归。新增的检查点测试覆盖缺失模板字段、不同模板及匹配模板三种情况。
`network/` 与 `util/` 的90个Python文件均通过语法解析；旧照片模板、旧TRIP模板常量及相关配置字符串检索结果为0。
未启动正式实验训练。

- [测试日志](clip-tests.log)
- [文件校验值与验证结果](verification.json)
- [本次修改差异](changes.patch)
