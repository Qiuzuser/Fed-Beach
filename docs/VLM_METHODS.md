# 当前 VLM 方法表

全参数基线 `fedavg_vlm` 训练 CLIP Vision Encoder、完整 Projector 和 Mistral-7B。
另有四类范式各三种方法，总计13种。†/‡ 表示迁移或结构改造，具体规则见对应说明。

| 范式 | Global | P | U |
|---|---|---|---|
| LoRA | FedAvg＋LoRA (`fedavglora_vlm`) | FedSA-LoRA-LLaVA† (`fedsalora_vlm`) | FedAvg＋PEGO-LLaVA† (`fedpego_vlm`) |
| Prompt | PromptFL-LLaVA† (`promptfl_vlm`) | FedPGP-LLaVA† (`fedpgp_vlm`) | TRIP-LLaVA† (`trip_vlm`) |
| Adapter | FedAvg＋Adapter–LLaVA† (`fedavgadapter_vlm`) | Ditto–Adapter–LLaVA† (`ditto_vlm`) | FedDG-GA–Adapter–LLaVA† (`feddgga_vlm`) |
| Selective | Selective Layer FT-LLaVA† (`selectivelayer_vlm`) | FedSPU-LLaVA† (`fedspu_vlm`) | FedAvg＋SPIDER‡ (`spider_vlm`) |

Selective仅保留Layer FT、FedSPU、FedAvg＋SPIDER，三者均接入原生Med/NeXT双骨干v2统一框架。

实验入口只有 `run_llava_med_benchmark.sh` 与 `run_llava_next_benchmark.sh`，
唯一Python训练入口为`main_vlm.py`，四个范式共用参数解析、训练、验证和恢复循环；`--alg`决定方法。shell共同接口为 `GPU_ID [all|full_lora|lora|prompt|adapter|selective|方法名] [all|0..3] [选项]`。
默认all涵盖全部13方法；每骨干四折、三档LR共156次候选。完整用法见[启动说明](VLM_LAUNCHERS.md)。

| 范围 | 统一入口的算法选择 | 配方说明 |
|---|---|---|
| 全参数 / LoRA | `--alg fedavg_vlm / fedavglora_vlm / fedsalora_vlm / fedpego_vlm` | [统一框架](VLM_UNIFIED_FULL_LORA.md) |
| Prompt | `--alg promptfl_vlm / fedpgp_vlm / trip_vlm` | [统一框架](VLM_UNIFIED_PROMPT.md) |
| Adapter | `--alg fedavgadapter_vlm / ditto_vlm / feddgga_vlm` | [统一框架](VLM_UNIFIED_ADAPTER.md) |
| Selective | `--alg selectivelayer_vlm / fedspu_vlm / spider_vlm` | [统一框架](VLM_UNIFIED_SELECTIVE.md) |

统一框架分别运行 LLaVA-Med v1.5-Mistral-7B 与 LLaVA-NeXT v1.6-Mistral-7B，
非量化 BF16 autocast、FP32 可训练主参数/梯度/状态、关闭 TF32，四源留一。
每轮广播后验证；四个范式v2均按角色选模：全局/泛化用G_val，个性化用P_val，同一最佳checkpoint报告全部G/P/U/O。Selective三方法均每轮重建AdamW，保留累计步数。
训练、解码、早停和效率口径以各框架说明为准；legacy 结果不自动具备统一协议资格。

三种 Adapter 共享32个 FFN 输出 Adapter 与完整预训练 Projector。
FedAvg 使用训练 QA 数加权；Ditto 只聚合上传分支并保留完整私有分支；
FedDG-GA 使用源验证反馈更新动态权重。FedAvg、FedDG-GA 的广播后 P=G。

```bash
# 每个模型分别预览全套实验
bash run_llava_med_benchmark.sh 0 all all --plan_only
bash run_llava_next_benchmark.sh 1 all all --plan_only

# 单独执行GA Adapter的四折三档LR实验
bash run_llava_med_benchmark.sh 0 feddgga_vlm all
```

原来的6个VLM shell和6个分散Python队列已移除；训练后端、参考资料与已有结果保留。
旧结果读取函数移至`util/vlm/legacy_reporting.py`，不再提供legacy套件启动命令。

2026-10-24 已移除 FedDAT、C2A、FedSDAF 的活动实现、模型分支、CLI、注册项、启动配置及专用测试/说明。
删除清单和文件校验值见 [审计清单](audits/vlm_feddgga_adapter_20261024/removed_methods.json)。
论文、参考仓库、历史实验产物不作为当前方法入口，旧检查点不会迁移为新 Adapter 结果。
其他 legacy 方法仍通过指纹函数补齐历史未使用字段默认值，避免清理专属 CLI 影响默认配方恢复。

2026-10-24已移除SubFLOT的活动实现、注册、CLI、启动配置及专用测试/说明；清单见[FedSPU审计](audits/vlm_fedspu_20261024/removed_methods.json)。历史产物与参考资料保留。
