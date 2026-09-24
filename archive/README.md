# 项目归档

这里保存旧入口、旧工具、原论文参考源码和历史报告，供追溯与人工恢复使用。当前实验入口和协议见 [项目README](../README.md) 与 [BENCHMARK_PROTOCOL.md](../BENCHMARK_PROTOCOL.md)。

归档文件不是当前可用入口：其中的绝对路径、依赖、超参数和数据格式保留了原样。不要将 archive 加入 PYTHONPATH 或批量执行归档脚本。

2026-09-24新增[CLIP方法清理归档](retired_clip_20260924/README.md)，活动方法收敛为FedAvg全参数加四类范式各三种。旧算法文件及清理前公共文件快照可按其独立manifest恢复。以下功能迁移记录描述2026-09-23归档时的状态；退出当前清单的方法专属测试随后一并归档。

## 目录

2026-09-25新增[VLM方法清理归档](retired_vlm_20260925/README.md)：7个退出清单的方法和清理前模型快照，活动VLM方法收敛为13种。

| 目录 | 内容 |
|---|---|
| legacy/ | 旧Python入口、旧汇总/监控/预处理/上传工具、旧检查脚本、旧损失绘图工具 |
| reference/fedclip/ | 原始FedCLIP参考项目，保留其readme、依赖、代码版权声明和图片 |
| reports/ | 历史状态与验证记录、原根目录结果报告，以及使用指南重写前快照 |
| retired_clip_20260924/ | 退出当前CLIP清单的方法、公共文件原始快照与独立校验清单 |
| retired_vlm_20260925/ | 退出当前VLM清单的7个方法、清理前模型快照与独立校验清单 |

原始参考项目的论文来源保留在 [fedclip/readme.md](reference/fedclip/readme.md)，项目许可证仍位于根目录 [LICENSE](../LICENSE)。

[manifest.json](manifest.json) 列出44个归档文件的原路径、归档路径及SHA-256校验值。这里的文件内容保持归档前原样，包括已有的未提交修改；当前文档重写前也保存了快照。恢复时应依据清单按需复制到独立目录核对，避免覆盖当前实现。

## 功能去向

| 旧文件 | 当前功能位置 |
|---|---|
| main.py、run_isic_parallel.py | 五个根目录benchmark脚本；main_leave_one_out.py、main_vlm.py |
| collect_results.py、collect_isic_results.py | tools/aggregate_results.py |
| collect_isic_results.parse_result_file | tools.aggregate_results.parse_result_file，保留旧/新均值与标准差格式兼容 |
| view_results.py | tools/aggregate_results.py --print；省略--print可生成Markdown和HTML |
| monitor_progress.py | tools/aggregate_results.py --watch --interval 10 |
| util/plot_loss.py | tools/plot_curves.py，支持旧损失CSV及当前metrics CSV |
| test_bitfit.py、test_lastkblocks.py、test_lppp_fix.py | tests/test_migrated_checks.py 中的真实模型构造、聚合、LP++前向/梯度/类别统计检查；已有 tests/test_clip_metrics.py 保留LP++状态测试 |
| test_components.py、verify_methods.py | 当前方法注册检查，以及 tests/test_launcher_protocol.py 的实际模拟命令检查 |
| verify_data.py、test_leave_one_out.py | tests/test_migrated_checks.py 的六客户端、70/10/20划分、可复现性、留出域隔离检查 |
| preprocess_covidxr.py | 当前数据加载器直接读取原始FL-COVID-XR/RSNA目录 |
| upload_pfl.sh、upload_when_ready.sh | 一次性历史上传任务，不进入当前实验流程 |

迁移后的数据检查使用模拟DataFrame调用真实加载器，不替代对实际数据文件完整性的检查。旧“检查源码字符串”及仅打印成功的检查未照搬；BitFit冻结文本分类头、Last-K保留归一化层冻结等断言按当前实现约定编写。

## 当前工作区

现有6个回归测试模块移至 tests/，当前指南移至 docs/；环境安装工具位于 tools/setup_vlm_env.sh，GPU诊断位于 tests/test_parallel_gpu.sh。运行测试：

~~~bash
python -m unittest discover -s tests -t . -q
python -m pytest
~~~

pytest.ini限定默认测试目录为tests并排除archive；unittest默认只递归可导入的测试包，archive及其子目录不含包初始化文件。启动器检查明确排除archive。当前代码不从archive导入模块。

数据、checkpoint、CLIP/、VLM/、VLM_1/、VLM_v1/及原始日志目录未移动。归档的是根目录结果报告，不是这些目录中的原始实验记录。
