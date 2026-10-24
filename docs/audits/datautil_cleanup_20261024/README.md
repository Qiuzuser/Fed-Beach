# datautil遗留代码清理（2026-10-24）

删除 `datautil/clip/datasplit.py`（333行）。上一轮分类时按直接导入关系将其归入CLIP；
进一步追踪发现，它唯一的外部导入位于 `util/clip/training.py`，且只被没有调用方的
`pretrain_model()` 使用。活动入口、算法、工具和测试均不调用该辅助预训练入口。

同时清理整条闲置依赖链：

- `util/clip/training.py` 中的 `pretrain_model()` 及专用导入。
- `datautil/clip/prepare_data.py` 中的 `get_whole_dataset()`、`fed_isic2019_w()`。
- VLM兼容加载器中未使用的 `DEFAULT_SPLIT_DIR` 导入。
- 更新目录说明与ISIC划分说明；ISIC隔离测试改为检查实际返回的可见客户端训练加载器。

剩余10个业务模块均有活动代码调用。ISIC兼容加载器仍供 `main_leave_one_out.py`、
历史CLIP模型及结果记录使用；VLM兼容加载器仍供 `util/vlm/legacy.py` 和
`tools/vlm/compare_fedsa_precision.py` 使用。VLM清单生成辅助仍属于当前重建工具的依赖，予以保留。

验证结果：85项测试全部通过（4.005秒），覆盖ISIC/Nuclei/VQA划分加载、
CLIP训练评估、LoRA/Prompt私有状态、断点恢复、记录与任务调度。
保留的ISIC加载器和CLIP训练函数逐一进行AST比较，函数与类实现保持一致；
281个活动Python文件通过语法解析，36份固定划分文件SHA256保持一致。
原始数据、实验结果、检查点及归档源码均未修改。

- [删除依据、剩余模块调用方与验证命令](cleanup.json)
- [测试日志](tests.log)
