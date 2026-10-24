# VLM Selective统一框架验收（2026-10-24）

当前协议：`vlm_mistral_selective_fp32_v2`。
Layer FT、FedSPU、FedAvg＋SPIDER均使用 `main_vlm_selective.py`，双骨干四折，G/P/U角色分别为G/P/U。
训练设置和方法差异见[统一说明](../../VLM_UNIFIED_SELECTIVE.md)。

| 验证 | 结果 | 记录 |
|---|---|---|
| Selective及共同VLM/启动器回归 | 198 passed，6 skipped | [regression.txt](regression.txt) |
| 三方法×Med/NeXT原生小模型，CPU BF16 | 6 passed | [native_cpu.txt](native_cpu.txt) |
| 三方法×Med/NeXT原生小模型，CUDA BF16 | 6 passed | [native_cuda.txt](native_cuda.txt) |
| 四源逐折隔离清单与保留QA核对 | 4折通过 | [data_folds.json](data_folds.json) |
| 三方法×双骨干×四折×三档学习率计划 | 72候选，按角色选择可见validation | [plan.json](plan.json) |
| 标准7B结构参数核算 | meta设备，不加载训练权重 | [parameter_budgets.json](parameter_budgets.json) |
| 固定版本作者代码核对 | Layer FT联合目标；SPIDER重要性、signed sum及锚点公式 | [reference_checks.json](reference_checks.json) |

6项跳过属于既有Adapter作者代码对照测试：旧参考目录已经移动，测试仍查找原路径。
本次新增Selective检查及FedSPU检查均未跳过。环境弃用警告来自固定Transformers版本的PyTorch注册接口。

覆盖范围包括：原始参数身份与冻结边界、GQA/SwiGLU/Norm预算、Projector梯度通路、
独立探测梯度对照、联合选层穷举对照、Block贡献者QA加权与并集广播、
FedSPU部分同步和个人历史、SPIDER逐步Adam/软掩码/固定锚点独立数值对照，
FP32梯度与moment、每轮优化器重建/跨轮日程、损坏checkpoint原子拒绝、
中断恢复与连续运行一致、严格最佳保存与min_delta早停分离、All/Open/Closed及选择成本汇总。
原生小模型另外验证Med pad与NeXT AnyRes完整视觉token、激活重算梯度一致、
冻结权重不变、官方greedy生成一致、64新token预算和超长报错。

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv-vlm-unified/bin/python -m pytest -q \
  tests/test_vlm_selective_framework.py tests/test_vlm_fedspu.py \
  tests/test_vlm_spider.py tests/test_vlm_selective_layer.py \
  tests/test_vlm_unified.py tests/test_vlm_unified_prompt.py \
  tests/test_vlm_unified_adapter.py tests/test_vlm_unified_ditto.py \
  tests/test_vlm_unified_feddgga.py tests/test_vlm_lora_prompt_framework.py \
  tests/test_launcher_protocol.py

OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv-vlm-unified/bin/python -m pytest -q \
  tests/test_vlm_selective_native.py tests/test_vlm_fedspu_native.py

CUDA_VISIBLE_DEVICES=2 VLM_TEST_DEVICE=cuda:0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv-vlm-unified/bin/python -m pytest -q \
  tests/test_vlm_selective_native.py tests/test_vlm_fedspu_native.py
```

[source_hashes.json](source_hashes.json)记录当前实现指纹；[environment.json](environment.json)记录依赖和资产状态。
此时Med、NeXT及CLIP视觉塔资产manifest均未complete，**未运行完整7B正式训练**。
小模型测试与meta参数统计不代表医学VQA准确率、完整7B实测GPU峰值或收敛结果。
