# 跨模型工具

此目录用于实际跨CLIP、SAM、VLM使用的命令行工具。
当前保留的26个脚本均有明确的模型归属，因此没有迁入公共执行脚本。

现有`aggregate_results.py`和`plot_curves.py`使用CLIP的方法表及BACC格式，归入`tools/clip/`。
数据下载、环境配置和各模型汇总器分别归所属模型目录。
供代码导入的公共函数位于`util/common/`。
