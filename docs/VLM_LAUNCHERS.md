# VLM两个统一实验入口

| Shell入口 | 固定骨干 |
|---|---|
| `run_llava_med_benchmark.sh` | LLaVA-Med v1.5-Mistral-7B |
| `run_llava_next_benchmark.sh` | LLaVA v1.6-Mistral-7B / LLaVA-NeXT |

两个入口使用同一调度器 `tools/vlm/run_vlm_benchmark.py` 和内部队列库 `util/vlm/queue.py`，
覆盖全参数基线以及LoRA、Prompt、Adapter、Selective各三种方法。算法、精度、数据、选模和优化配方沿用各自当前统一协议。
环境准备脚本保留；原来的6个VLM实验shell和6个分散Python队列入口已删除。
Python训练入口已合并为`main_vlm.py`，由`--alg`选择全部13种方法，`--backbone`选择Med/NeXT。原四个分散训练入口已删除。

```bash
bash run_llava_med_benchmark.sh  GPU_ID [方法或范式] [all或折号] [选项]
bash run_llava_next_benchmark.sh GPU_ID [方法或范式] [all或折号] [选项]
```

默认GPU取`CUDA_VISIBLE_DEVICES`或0，只接受一个物理GPU编号；客户端在该卡串行训练。
默认方法为`all`，默认折为`all`（0..3）。**默认执行实验；`--plan_only`或`VLM_PLAN_ONLY=1`仅输出JSONL计划，不创建结果目录。**
每个脚本固定自己的骨干，不能通过`--backbone`、`--backbones`、`VLM_MODEL`切换模型。
两个模型可以使用不同GPU同时启动，队列锁按骨干隔离；同骨干同输出根的重复调度会拒绝，防止重复训练。

| 选择 | 方法数 | 四折实验数 | 默认学习率候选训练次数 |
|---|---:|---:|---:|
| `all` | 13 | 52 | 156 |
| `full` / `fedavg_vlm` | 1 | 4 | 12 |
| `full_lora` | 4 | 16 | 48 |
| `lora` / `prompt` / `adapter` / `selective` | 3 | 12 | 36 |
| 任一具体方法 | 1 | 4 | 12 |

`all`现在包含全部13种方法。每折默认0.3×/1×/3×参考学习率，只用可见validation选候选；
所选候选才运行test/U。G/U方法用G_val、P方法用P_val，完整检查点兼容时自动恢复。
`--single_lr`表示只用参考学习率的显式消融；`--lr_multipliers`可指定另一组，变化会记录到计划与结果。

```bash
# 预览两个模型的全部实验（分别156次候选训练）
bash run_llava_med_benchmark.sh 0 all all --plan_only
bash run_llava_next_benchmark.sh 1 all all --plan_only

# 正式执行两个模型的全套实验，权重和数据需先准备完整
bash run_llava_med_benchmark.sh 0 all all
bash run_llava_next_benchmark.sh 1 all all

# 医学模型Selective三方法，全部四折
bash run_llava_med_benchmark.sh 0 selective all

# 通用模型LoRA三方法，只留出客户端2
bash run_llava_next_benchmark.sh 1 lora 2

# 单个方法、单折及明确的超参数
bash run_llava_med_benchmark.sh 0 ditto_vlm 1 --ditto_lambda 1
bash run_llava_next_benchmark.sh 1 feddgga_vlm 0 --ga_step_size 0.2

# 单LR诊断（不作为默认三档搜索结果）
bash run_llava_med_benchmark.sh 0 fedspu_vlm 0 --single_lr --plan_only
```

支持`--seed`、`--python`、`--output_root`（别名`--root`）、`--assets`、`--data_root`、`--split_dir`；
方法选项包括`--ditto_lambda`、`--ga_step_size`、`--spu_target_fraction`、`--sel_balance`及现有Prompt参数。
环境变量为`VLM_PYTHON`、`VLM_PLAN_ONLY`、`VLM_SAVE_DIR`、`VLM_ASSETS`、`VLM_DATA_ROOT`、`VLM_SPLIT_DIR`、`VLM_SEED`、`VLM_UNSEEN_CLIENT`。
原有`VLM_DITTO_LAMBDA`、`VLM_GA_STEP_SIZE`、`VLM_SPU_TARGET_FRACTION`继续生效，显式CLI优先。
`VLM_RECIPE=legacy`不进入新实验入口；历史算法实现和已有结果保留。

结果路径继续为：

```text
result/VLM/<范式协议版本>/<骨干>/<方法>/unseen<折>_seed<种子>/
  lr0.3/  lr1/  lr3/  selection.json
```

`--output_root`替换上面的`result/VLM`，不是某个具体范式子目录。
每个范式执行后刷新其`summary.json/csv/md`，Med与NeXT分别标记，汇总写入使用短时锁。
训练日志、最佳/最新完整状态、预测JSONL、效率和源码快照继续由原训练框架保存。
新旧代码指纹不同的checkpoint不会强行续训；重新执行同一新入口会自动恢复兼容任务。

旧报告读取与GPU采样函数移至`util/vlm/legacy_reporting.py`，历史精度比较工具仍可使用；
它没有实验启动命令。删除清单及验证见[入口审计](audits/vlm_launchers_20261024/README.md)。

## 单次训练入口

所有范式统一使用`main_vlm.py`；该入口运行一个方法、一个骨干和一个留出折。
两份shell入口在其上安排方法、四折及学习率搜索。

```bash
# 查看全部13方法与公共/范式参数
.venv-vlm-unified/bin/python main_vlm.py --help

# 只核验留出折数据，不加载模型
.venv-vlm-unified/bin/python main_vlm.py --alg fedspu_vlm --backbone llava_med --unseen 0 --data_only

# 完整资产准备后，按方法默认学习率运行一个实验并恢复兼容状态
CUDA_VISIBLE_DEVICES=0 .venv-vlm-unified/bin/python main_vlm.py \
  --alg ditto_vlm --backbone llava_med --unseen 0 --resume
```

方法注册与模型/训练器选择集中在`util/vlm/registry.py`；算法实现及版本化配方仍按模块组织。
普通LoRA/Prompt参考LR为1e-4，Adapter为5e-5，Full FT/Selective为2e-5，Projector为2e-5。
各方法的私有状态、特殊聚合、优化器生命周期和G/P/U选模按原配方执行。
旧主程序需要的解析、日志、结果读取等函数位于`util/vlm/legacy.py`，没有独立CLI；
仅供明确的历史精度对照工具和已有结果复核，当前shell及训练入口不导入该模块。
此次合并的默认配方比对、测试和删除记录见[验收](audits/vlm_main_20261024/README.md)。
