# 实验工具目录

按实际用途分为`clip / sam / vlm / common`。分类后进一步归档5个过时的环境/自检脚本，当前保留26个工具脚本。
六个模型shell入口位于项目根目录，统一调用这里的调度实现；Python训练入口为`main_clip.py`、`main_sam.py`、`main_vlm.py`。

```text
tools/
├── clip/       # 11个脚本：ISIC、CLIP资产、调度、汇总与历史复核
├── sam/        # 4个脚本：Nuclei、标签校验、SAM/MedSAM调度与汇总
├── vlm/        # 11个脚本：VQA、模型/环境、调度、汇总与精度对照
└── common/     # 预留给真正跨模型使用的命令行工具
```

| 类别 | 工具 |
|---|---|
| CLIP数据准备/核验 | [prepare_isic2019_split.py](clip/prepare_isic2019_split.py)、[audit_isic2019.py](clip/audit_isic2019.py) |
| CLIP资产/环境 | [prepare_clip_unified_models.py](clip/prepare_clip_unified_models.py)、[activate_clip_unified_env.sh](clip/activate_clip_unified_env.sh) |
| CLIP调度/汇总 | [run_clip_benchmark.sh](clip/run_clip_benchmark.sh)、[run_clip_unified.py](clip/run_clip_unified.py)、[summarize_clip_unified.py](clip/summarize_clip_unified.py) |
| CLIP历史复核/绘图 | [run_isic_legacy_benchmark.sh](clip/run_isic_legacy_benchmark.sh)、[run_clip_suite.py](clip/run_clip_suite.py)、[aggregate_results.py](clip/aggregate_results.py)、[plot_curves.py](clip/plot_curves.py) |
| SAM数据/标签 | [prepare_nuclei_split.py](sam/prepare_nuclei_split.py)、[verify_sam_labels.py](sam/verify_sam_labels.py) |
| SAM/MedSAM调度/汇总 | [run_sam_benchmark.sh](sam/run_sam_benchmark.sh)、[summarize_sam.py](sam/summarize_sam.py) |
| VQA数据准备 | [prepare_vlm_data.py](vlm/prepare_vlm_data.py)，内部调用[基础划分](vlm/prepare_vlm_base_split.py)和[逐折排重](vlm/prepare_vlm_source_split.py) |
| VQA下载/提取 | [download_vlm_files.py](vlm/download_vlm_files.py)、[prepare_pathvqa.py](vlm/prepare_pathvqa.py) |
| VLM资产/环境 | [prepare_vlm_unified_assets.py](vlm/prepare_vlm_unified_assets.py)、[setup_vlm_unified_env.sh](vlm/setup_vlm_unified_env.sh) |
| VLM调度/汇总 | [run_vlm_benchmark.py](vlm/run_vlm_benchmark.py)、[summarize_vlm_unified.py](vlm/summarize_vlm_unified.py) |
| VLM专项历史对照 | [compare_fedsa_precision.py](vlm/compare_fedsa_precision.py)、[run_fedsa_matched.py](vlm/run_fedsa_matched.py) |

当前CLIP使用`activate_clip_unified_env.sh`；当前原生VLM环境由`setup_vlm_unified_env.sh`准备。
数据准备/下载工具支持当前数据重建；CLIP旧结果汇总/绘图和FedSA专项对照工具各有独立用途，继续保留。
`aggregate_results.py`、`plot_curves.py`依赖CLIP的方法表/BACC格式，归入CLIP目录。
目前没有可直接归入`common`的跨模型执行脚本，该目录先保留说明及包初始化；供代码导入的共用函数在`util/common/`。

```bash
# 根目录模型入口：预览实验计划
CLIP_PLAN_ONLY=1 bash run_biomedclip_benchmark.sh 0 all all
SAM_PLAN_ONLY=1 bash run_medsam_benchmark.sh 1 all all
bash run_llava_med_benchmark.sh 2 all all --plan_only

# 新路径示例
python tools/clip/prepare_isic2019_split.py --help
python tools/sam/verify_sam_labels.py --help
.venv-vlm-unified/bin/python tools/vlm/prepare_vlm_data.py --help
.venv-vlm-unified/bin/python tools/vlm/summarize_vlm_unified.py --help
```

当前数据范围及固定数量见[dataset/README.md](../dataset/README.md)。
脚本间调用、Python导入、项目根路径计算、源码快照以及当前文档均使用新路径。
受校验清单保护的数据产物说明、历史审计和结果快照保留原样；其中旧命令的对应新路径可查迁移映射。
实验配方、方法/骨干/留出折选择及输出路径由既有框架管理。
[迁移与验收记录](../docs/audits/tools_layout_20261024/README.md)。
[历史工具清理与保留依据](../docs/audits/tools_cleanup_20261024/README.md)。
