# tools目录分类验收（2026-10-24）

31个既有脚本已迁入`tools/clip`、`tools/sam`、`tools/vlm`，并建立`tools/common`。
脚本名保持原名，根目录六个模型shell入口调用对应模型目录中的调度实现。
原扁平脚本已移走；导入、内部子进程调用、根目录计算、源码快照与当前文档均使用新路径。

| 目录 | 脚本数 | 分类依据 |
|---|---:|---|
| clip | 12 | ISIC数据、CLIP资产/环境、当前和历史调度、BACC汇总与绘图 |
| sam | 4 | Nuclei划分、二值标签校验、SAM/MedSAM调度及汇总 |
| vlm | 15 | VQA数据、模型/环境、当前调度、EM汇总及历史精度对照 |
| common | 0 | 已建立说明及包初始化；当前没有真正跨模型的执行脚本 |

`aggregate_results.py`和`plot_curves.py`使用CLIP的方法表/BACC格式，因此归入CLIP。
公共库函数继续放在`util/common`，不为填充目录而复制或新增工具。

[migration.json](migration.json)记录迁移前后路径、SHA256以及清理的15个旧字节码缓存。
[updated_references.json](updated_references.json)记录批量更新的95个引用文件，
[source_hashes.json](source_hashes.json)记录最终工具脚本和六个根入口的源码指纹。
用法见[tools说明](../../../tools/README.md)。

| 验证 | 结果 | 记录 |
|---|---|---|
| VLM、六入口、方法配方、汇总/恢复、辅助目录回归 | 187通过 | [vlm_launcher_tests.txt](vlm_launcher_tests.txt) |
| CLIP/SAM调度、报告工具、数据及各范式回归 | 65通过 | [clip_sam_tool_tests.txt](clip_sam_tool_tests.txt) |
| 目录、跨工作目录CLI、环境路径、数据校验与源码快照 | 6通过 | [layout_tests.txt](layout_tests.txt) |
| 全部Python/Shell语法与最终指纹 | 通过 | [source_hashes.json](source_hashes.json) |

共258项检查通过。测试使用临时目录、小模型或Python替身；没有启动正式实验、下载模型/数据或安装依赖。
环境安装脚本测试使用替身解释器检查requirements路径，未执行pip。
下载器保持原有位置参数接口，不提供`--help`；其数据根路径通过模块检查验证。

六个实际shell入口的迁移前后计划逐项一致（仅工具路径发生迁移）：

| 模型 | 折实验数 | 候选训练数 |
|---|---:|---:|
| BiomedCLIP | 78 | 234 |
| OpenAI CLIP | 78 | 234 |
| SAM | 91 | 91 |
| MedSAM | 91 | 91 |
| LLaVA-Med | 52 | 156 |
| LLaVA-NeXT | 52 | 156 |

共442个折实验，比较结果见[plan_comparison.json](plan_comparison.json)，原始计划保存在本目录的`before_*`与`after_*`。
方法、骨干、折、训练参数和输出路径均由现有框架生成，没有重定配方或扩展训练范围。
36份受校验的数据划分记录/说明字节保持一致，哈希见[protected_split_hashes.json](protected_split_hashes.json)。
受校验的数据产物、历史审计和已有实验快照保留原路径记录；其中旧命令可按迁移表定位新脚本。

隔离源码测试覆盖Full FT/LoRA、Prompt、Adapter、Selective四种VLM快照；
调度器从独立临时根目录调用快照内的`main_vlm.py`，不借用工作区模块。
CLIP源码快照和六入口的跨目录/带空格路径由既有启动器测试覆盖。
FedSA对照工具冻结的worker路径改为相对于项目根目录保留`tools/vlm/`层级。
