# 当前 benchmark 使用指南

在项目根目录执行下列命令。正式实验协议见 [BENCHMARK_PROTOCOL.md](../BENCHMARK_PROTOCOL.md)，入口总览见 [README.md](../README.md)。

## 五个实验入口

| 实验 | 脚本 | 留出域设置 |
|---|---|---|
| ISIC | run_isic_benchmark.sh | 6折 |
| GDR | run_gdr_benchmark.sh | 6折 |
| Camelyon17 | run_camelyon17_benchmark.sh | 5折 |
| COVID-XR | run_covidxr_benchmark.sh | QU/GZ/UMontreal/RSNA，4折 |
| VLM | run_vlm_benchmark.sh | SLAKE六客户端，VQA-RAD固定泛化域 |

最大200轮，默认每轮1个本地epoch（CLIP FedSelect的LocalAlt两遍数据例外见协议）；CLIP batch32，VLM batch16。每5轮评估，patience8、最少50轮。模型非量化、BF16微调，方法保留自己的优化器及结构参数。完整的选模、通信和显存口径以协议为准。

## 启动与续训

先激活所需Python环境，或设置 CLIP_PYTHON / VLM_PYTHON 指向解释器。CLIP_DATA_ROOT 是数据集父目录；VLM使用 VLM_DATA_ROOT 和 VLM_MODEL。输出目录及种子分别由 CLIP_SAVE_DIR / CLIP_SEED、VLM_SAVE_DIR / VLM_SEED 控制。

~~~bash
# GPU 0、1运行ISIC全部主表方法、全部折
bash run_isic_benchmark.sh 0,1 all all

# 单方法全部折 / 单折
bash run_gdr_benchmark.sh 0 fedavglora all
bash run_camelyon17_benchmark.sh 1 fedselect 2

# COVID-XR全部13种方法
bash run_covidxr_benchmark.sh 0,1 all all

# VLM各方法串行，每个方法使用所列GPU分配客户端
bash run_vlm_benchmark.sh 0,1 all

# 查看方法清单
bash run_isic_benchmark.sh --help
~~~

CLIP的 all 只运行[当前13种方法](CLIP_METHODS.md)，VLM的 all 只运行[当前13种方法](VLM_METHODS.md)，两者均为FedAvg全参数基线加四类范式各三种方法。重复调用相同命令会恢复兼容checkpoint；旧协议checkpoint不会自动变成当前协议。CLIP同一GPU的任务串行执行。

COVID-XR必须先生成[四源清理和固定划分清单](COVIDXR_SPLIT.md)。所有方法及训练seed复用同一成员划分；原始CT、隔离样本及Pakistani不会被读入。QU仍缺患者映射时，默认入口拒绝启动，不能以图像文件名代替患者ID。默认新结果目录为`CLIP_v3/COVIDXR_four_sources_audited/`。

ISIC入口将产物写入`CLIP_SAVE_DIR/方法名/`；其他数据集沿用原目录布局。统一汇总工具支持这两种布局，方法子目录存在时优先读取子目录，不混入外层历史结果。ISIC整套后台队列可使用`tools/run_clip_suite.py --gpus 0,2,3,4,5 --save-dir CLIP_new/ISIC --data-root /data/zlh/datasets --detach`，外层每60秒刷新指标、进度及完整配置；已完成且配置一致的折会跳过。不要与普通脚本并发运行同一折。

## 查看结果与进度

CLIP的结果解析、查看、进度监控均由 tools/aggregate_results.py 提供。它读取文本/CSV，不加载checkpoint模型张量。指定实际计划折数，避免将只完成1折误报成1/1。

~~~bash
# 只读查看一次
python tools/aggregate_results.py --save_dir CLIP_v3/ISIC --folds 6 --print

# 每10秒刷新；Ctrl+C停止
python tools/aggregate_results.py --save_dir CLIP_v3/COVIDXR_four_sources_audited --folds 4 --watch --interval 10

# 生成Markdown和HTML，默认写到所选输出目录内
python tools/aggregate_results.py --save_dir CLIP_v3/ISIC --folds 6

# 单任务日志
tail -f CLIP_v3/ISIC/logs/fedavglora_unseen2_seed0.log
~~~

Complete表示存在可解析且G/P/U/O齐全的最终结果文件；Recorded only表示仅存在CSV记录，可能仍在运行，也可能已中断。没有查询进程状态，不能由CSV存在推断任务正在运行。CSV回退的分数是已记录checkpoint的暂时结果；用于论文的结果以最终输出为准。

VLM结果保留在 VLM_v3/，上述工具的折数和方法表用于CLIP；VLM训练日志和每个方法的结果文件沿用原训练入口输出。

## 绘图

~~~bash
python tools/plot_curves.py CLIP_v3/ISIC/fedavglora_biomedclip_lora_unseen2_seed0_metrics.csv
python tools/plot_curves.py --all --save_dir CLIP_v3/ISIC
python tools/plot_curves.py --alg fedavglora --save_dir CLIP_v3/ISIC
~~~

单文件模式也兼容仅包含 round、train_loss_mean、val_loss_mean 的旧损失CSV。默认生成独立的 *_curves.png，不覆盖输入CSV。

## 测试和归档

~~~bash
python -m unittest discover -s tests -t . -q
# 或在安装pytest的环境中：
python -m pytest
~~~

测试使用CPU小模型、模拟数据和模拟启动命令，不下载模型、不运行真实benchmark。VLM的GPU专用依赖在现有CPU测试夹具中替代，不代表验证了GPU优化器执行。

历史入口、检查脚本、报告和参考源码见 [archive/README.md](../archive/README.md)。退出当前清单的算法与模型快照分别见[CLIP归档](../archive/retired_clip_20260924/README.md)和[VLM归档](../archive/retired_vlm_20260925/README.md)。archive不参与默认测试发现或启动器扫描。数据、checkpoint及原始实验结果目录保持原位。
