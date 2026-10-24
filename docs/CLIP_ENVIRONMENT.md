# CLIP当前统一环境

BiomedCLIP与OpenAI CLIP实验使用`.venv-clip-unified`和`requirements-clip-unified.txt`。
模型权重、tokenizer及校验信息按统一框架放在`checkpoints/CLIP/`。

```bash
# 环境已准备时，从项目根目录激活
source tools/clip/activate_clip_unified_env.sh
python main_clip.py --help

# 查看固定模型资产准备选项
python tools/clip/prepare_clip_unified_models.py --help

# 预览两个模型的全套实验
CLIP_PLAN_ONLY=1 bash run_biomedclip_benchmark.sh 0 all all
CLIP_PLAN_ONLY=1 bash run_openai_clip_benchmark.sh 1 all all
```

当前实验使用非量化FP32并关闭AMP/TF32；方法、六折、学习率搜索、评估和恢复说明见
[CLIP统一框架](CLIP_UNIFIED_LORA.md)及[方法表](CLIP_METHODS.md)。
当前激活脚本设置`CLIP_UNIFIED_PYTHON`，根目录入口默认也会使用该虚拟环境。

2026-09-24的旧服务器环境、旧缓存目录及其自检记录已保存在
[历史环境说明](../archive/retired_tools_20261024/docs/CLIP_ENVIRONMENT.md)。
旧激活脚本指向的`.venv`在当前工作区不存在，已从活动工具目录移出。
历史实验复核需使用对应实验保存的软件环境和源码，不将旧结果混入当前统一协议。
