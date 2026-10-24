# VLM当前统一环境

LLaVA-Med与LLaVA-NeXT的当前实验共用`.venv-vlm-unified`、`requirements-vlm-unified.txt`
及唯一Python训练入口`main_vlm.py`。原生源码、模型、视觉塔、tokenizer和处理器在`checkpoints/VLM/`按固定版本管理。

```bash
# 准备当前Python 3.10环境
bash tools/vlm/setup_vlm_unified_env.sh

# 准备固定原生模型资产（配置、完整权重、tokenizer/processor及源码）
.venv-vlm-unified/bin/python tools/vlm/prepare_vlm_unified_assets.py

# 数据预检，不加载模型
.venv-vlm-unified/bin/python main_vlm.py --alg fedavglora_vlm --backbone llava_med --unseen 0 --data_only

# 完整资产与数据身份校验，不训练
.venv-vlm-unified/bin/python main_vlm.py --alg fedavglora_vlm --backbone llava_med --unseen 0 --validate_only

# 预览两个模型的实验计划
bash run_llava_med_benchmark.sh 0 all all --plan_only
bash run_llava_next_benchmark.sh 1 all all --plan_only
```

模型校验要求完整的固定资产；`--metadata_only`下载的配置和处理器用于小模型检查，不构成完整7B权重。
训练使用BF16 autocast、FP32可训练主参数/梯度/优化器状态，关闭TF32；完整说明见
[统一框架](VLM_UNIFIED_FULL_LORA.md)和[两个实验入口](VLM_LAUNCHERS.md)。
四个数据来源为SLAKE-EN、VQA-RAD、VQA-Med 2019、PathVQA，固定划分说明见[数据目录](../dataset/VLM/README.md)。

当前方法的小型原生训练/生成检查由`tests/test_vlm_unified_native.py`、
`tests/test_vlm_unified_prompt_native.py`、`tests/test_vlm_unified_adapter_native.py`、
`tests/test_vlm_selective_native.py`和`tests/test_vlm_fedspu_native.py`覆盖。
需要使用真实权重做有界检查时，可用`main_vlm.py`的`--smoke_samples`和`--rounds`，
并指定独立`--output`；其输出标记为smoke，不作为正式实验结果汇总。

2026-09-25的H20环境、旧模型路径及单样本自检结果保存在
[历史环境说明](../archive/retired_tools_20261024/docs/VLM_ENVIRONMENT.md)。
旧环境安装/激活与旧配方自检脚本已移至`archive/retired_tools_20261024/`。
专项FedSA精度及匹配配方对照工具继续保留，使用对应历史实验的环境、权重和完整状态，
不会自动转换为当前统一实验。
