# util目录分类验收（2026-10-24）

36个既有模块已按实际依赖迁入`util/clip`、`util/sam`、`util/vlm`、`util/common`。
扁平层只保留包初始化文件及目录说明，没有旧路径转发模块；历史结果、论文与源码快照中的旧记录保留。
完整目录及用途见[util说明](../../../util/README.md)。

| 分类 | 迁入既有模块数 | 用途 |
|---|---:|---|
| clip | 13 | CLIP配方、BACC、模型选择、记录、优化辅助及旧兼容配置 |
| sam | 5 | SAM/MedSAM配方、Dice、效率及掩码优化器 |
| vlm | 14 | VLM配方、EM、方法注册、队列、优化辅助与旧工具兼容 |
| common | 4 | 公共选模、GA、联合选层与共享Prompt日程 |

另新增`common/randomness.py`，从CLIP和VLM配置中提取已有种子计算函数，明确保留JSON和tuple repr两套原规则。
VLM历史数据加载原本借用了CLIP的JSON种子函数，现直接依赖公共模块。
输入/输出种子对照通过；新增5个包初始化文件不执行模型导入。

[migration.json](migration.json)记录36项迁移前后路径和SHA256；
[updated_references.json](updated_references.json)记录批量更新的引用文件；
[source_hashes.json](source_hashes.json)记录最终辅助模块指纹。

| 检查 | 结果 | 记录 |
|---|---|---|
| CLIP回归 | 175通过，3跳过（总178） | [clip_tests.txt](clip_tests.txt) |
| SAM/MedSAM回归 | 178通过 | [sam_tests.txt](sam_tests.txt) |
| VLM、统一入口、目录及快照回归 | 366通过，8跳过 | [vlm_tests.txt](vlm_tests.txt) |
| 公共协议、数据划分、图像与结果工具 | 45通过 | [shared_data_tests.txt](shared_data_tests.txt) |
| 目录与隔离快照专项复核 | 5通过，包含在VLM回归内 | [snapshot_recheck.txt](snapshot_recheck.txt) |
| CLIP隔离源码快照 | 26配置成功加载，ROOT指向快照根目录 | [clip_snapshot.json](clip_snapshot.json) |

共764项通过、11项跳过：1项需显式开启的BiomedCLIP CUDA检查，以及10项缺少外部作者参考代码的对照检查。
没有启动正式实验或改动已有权重。测试中的小模型和模拟数据结果不作为论文实验成绩。

默认配方对照覆盖三类任务、各两个骨干、每骨干13方法，共78组。
精度、训练预算、batch、早停、选模、学习率、聚合及私有状态声明与迁移前一致：

- [CLIP/SAM迁移前](before_clip_sam.json) / [迁移后](after_clip_sam.json)：52组。
- [VLM迁移前](before_vlm.json) / [迁移后](after_vlm.json)：26组。
- [JSON种子](before_json_seeds.json) / [repr种子](before_repr_seeds.json)：原输出逐项一致。

根路径计算随目录深度调整，数据、模型和结果默认路径一致。
`SOURCE_FILES`使用新包路径并纳入包初始化和公共种子模块。
隔离测试另发现VLM原源码清单漏掉`datautil/split_common.py`，现已补齐；
Full FT/LoRA、Prompt、Adapter、Selective四种源码快照均可从临时目录独立加载，不借用工作区。

回归覆盖当前全部方法表，以及G/P/U评价、样本加权与特殊聚合、私有状态、严格最佳保存/
min_delta早停分离、优化器生命周期、完整恢复和效率统计。
本次仅重排模块并修复源码清单完整性，没有重定实验数值配方。
