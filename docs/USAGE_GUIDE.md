# 当前 benchmark 使用指南

在项目根目录执行。CLIP方法与全部参数见[模型入口说明](CLIP_METHODS.md)，
SAM与MedSAM见[SAM入口说明](SAM_METHODS.md)，VLM见[VLM方法清单](VLM_METHODS.md)。

## CLIP两个模型入口

| 模型 | 脚本 | 默认预算 |
|---|---|---|
| BiomedCLIP ViT-B/16＋PubMedBERT | `run_biomedclip_benchmark.sh` | 13方法×6折×3档LR＝234次训练 |
| OpenAI CLIP ViT-B/16 | `run_openai_clip_benchmark.sh` | 13方法×6折×3档LR＝234次训练 |

两脚本固定各自骨干，共用Fed-ISIC2019数据、统一预处理和各范式配置。
非量化FP32、关闭AMP/TF32；batch32、每客户端每轮通常1个epoch；最多200轮、每轮验证、
至少50轮、40次验证不改善早停。G/U方法按G_val、P方法按P_val选模，test/U不参与学习率和轮次选择。

```bash
source tools/clip/activate_clip_unified_env.sh
# 只查看计划，不创建实验输出、不训练
CLIP_PLAN_ONLY=1 bash run_biomedclip_benchmark.sh 0,1 all all
CLIP_PLAN_ONLY=1 bash run_openai_clip_benchmark.sh 2,3 all all

# 正式运行一个范式；重复调用会恢复兼容checkpoint
bash run_biomedclip_benchmark.sh 0,1 lora all
bash run_openai_clip_benchmark.sh 2,3 selective all

# 单方法单折，仍搜索三档LR
bash run_biomedclip_benchmark.sh 0 fedavglora 2 --seed 7

# 查看全部选项
bash run_biomedclip_benchmark.sh --help
bash run_openai_clip_benchmark.sh --help
```

第二参数支持`all`、`lora`、`full_lora`、`prompt`、`adapter`、`selective`或单方法名；
第三参数为`all`或留出客户端编号0..5。每个三方法范式每骨干为18项折实验/54次训练，
`full_lora`额外加入全参数基线，共24项/72次训练。`--single_lr`可显式只跑参考LR，须单独报告预算变化。

环境变量`CLIP_UNIFIED_PYTHON`、`CLIP_UNIFIED_DATA_ROOT`、`CLIP_UNIFIED_ASSETS`、
`CLIP_UNIFIED_SAVE_DIR`分别覆盖Python、当前ISIC目录、固定权重目录和输出根。
默认解释器为`.venv-clip-unified/bin/python`。额外选项必须放在三个位置参数之后。
骨干由入口名称确定，`CLIP_BACKBONES`不再改变它；切换骨干请使用另一脚本。

## 结果与队列

默认产物位于`result/CLIP/<骨干>/<方法>/unseenN_seedS/`，每档LR位于其`trials/`子目录，
完成后`result.json`记录按可见validation选出的配置、G/P/U/O及搜索成本。
每次启动会保存独立代码快照、`launch_manifest.json`和`queue_status.json`，位于`result/CLIP/_run/`。
每GPU一个串行队列；默认等待空闲显存达到16000 MiB再开始任务，可用`--min_free_mib`修改。

```bash
python tools/clip/summarize_clip_unified.py --root result/CLIP
tail -f result/CLIP/biomedclip/fedavglora/unseen2_seed0/train.log
```

不同骨干分目录，兼容性检查保护权重、数据和配方身份。汇总只读取完成的实验结果；
计划、排队状态或短程测试不能当作正式性能结果。

## 其他模型与历史配方

SAM-B使用`run_sam_benchmark.sh`，MedSAM使用`run_medsam_benchmark.sh`，
接口为`GPU_IDS [all|范式|方法名] [all|0..6]`；`SAM_PLAN_ONLY=1`只查看计划。
VLM继续使用`run_llava_med_benchmark.sh` / `run_llava_next_benchmark.sh`，具体配置以[VLM说明](VLM_METHODS.md)为准。

旧ISIC启动脚本移至`tools/clip/run_isic_legacy_benchmark.sh`，仍调用`main_leave_one_out.py`，
保留历史优化/评估配方。`tools/clip/run_clip_suite.py`和`tools/clip/aggregate_results.py`用于该旧产物格式，
当前两个CLIP模型入口使用`tools/clip/run_clip_unified.py`和`tools/clip/summarize_clip_unified.py`。
旧的五个CLIP范式/单方法shell脚本已合并，当前实验不再从这些旧路径启动。
