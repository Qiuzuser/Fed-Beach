# Fed-ISIC2019 Benchmark 完整验证报告

**验证时间**: 2026-05-12  
**验证人**: Claude  
**状态**: ✅ 所有验证通过，系统就绪

---

## 验证总结

| 验证项 | 状态 | 详情 |
|--------|------|------|
| ✅ 14 个微调方法配置 | 通过 | 所有算法和模型类正确加载 |
| ✅ Fed-ISIC2019 数据加载 | 通过 | 6 客户端，8 类别，70/10/20 划分 |
| ✅ 4 GPU 并行配置 | 通过 | GPU 0,1,2,3 正确并行执行 |
| ✅ 增量结果保存 | 通过 | 单次实验和最终平均结果自动保存 |

---

## 1. 微调方法验证 ✅

### 验证结果
```
14/14 个方法配置正确
```

### 方法列表

| 序号 | 方法名称 | 算法 | 模型 | 学习率 | 迭代次数 |
|------|---------|------|------|--------|---------|
| 1 | Zero-shot CLIP | zeroshot | biomedclip_zeroshot | 1e-4 | 1 |
| 2 | FedAvg+Full-FT | fedavg | biomedclip | 1e-4 | 300 |
| 3 | PromptFL | promptfl | biomedclip_prompt | 1e-3 | 300 |
| 4 | FedOTP | fedotp | biomedclip_otp | 1e-3 | 300 |
| 5 | FedAPT | fedapt | biomedclip_apt | 1e-3 | 300 |
| 6 | FedCLIP | fedclip | biomedclip_fedclip | 1e-3 | 300 |
| 7 | FACMIC | facmic | biomedclip_facmic | 1e-3 | 300 |
| 8 | CLIP-Adapter | clipadapter | biomedclip_adapter | 1e-3 | 300 |
| 9 | FedAvg-LoRA | fedavglora | biomedclip_lora | 1e-3 | 300 |
| 10 | FedSA-LoRA | fedsalora | biomedclip_lora | 1e-3 | 300 |
| 11 | FFA-LoRA | ffalora | biomedclip_ffalora | 1e-3 | 300 |
| 12 | LP++ | lppp | biomedclip_lppp | 1e-2 | 300 |
| 13 | BitFit | bitfit | biomedclip_bitfit | 1e-4 | 300 |
| 14 | Last-K Blocks | lastkblocks | biomedclip_lastkblocks | 1e-4 | 300 |

### 特殊说明
- **Zero-shot CLIP**: 需要网络访问下载模型，如果网络不可达会失败
- **其他 13 个方法**: 可以正常运行

---

## 2. 数据加载验证 ✅

### 验证结果
```
✓ 6 个客户端数据加载正确
✓ 8 个类别
✓ 数据划分: 70% train, 10% val, 20% test
✓ Leave-One-Out 机制正常工作
```

### 数据统计

| 客户端 | 训练集 | 验证集 | 测试集 | 总计 | 训练% | 验证% | 测试% |
|--------|--------|--------|--------|------|-------|-------|-------|
| Client 0 | 8,689 | 1,241 | 2,483 | 12,413 | 70.0% | 10.0% | 20.0% |
| Client 1 | 2,768 | 395 | 791 | 3,954 | 70.0% | 10.0% | 20.0% |
| Client 2 | 2,355 | 336 | 672 | 3,363 | 70.0% | 10.0% | 20.0% |
| Client 3 | 1,582 | 225 | 452 | 2,259 | 70.0% | 10.0% | 20.0% |
| Client 4 | 574 | 81 | 164 | 819 | 70.1% | 9.9% | 20.0% |
| Client 5 | 308 | 43 | 88 | 439 | 70.2% | 9.8% | 20.0% |
| **总计** | **16,276** | **2,321** | **4,650** | **23,247** | **70.0%** | **10.0%** | **20.0%** |

### Leave-One-Out 验证
- ✅ Unseen Client 0: 12,413 样本用于泛化测试
- ✅ Unseen Client 1: 3,954 样本用于泛化测试
- ✅ Unseen Client 2: 3,363 样本用于泛化测试
- ✅ Unseen Client 3: 2,259 样本用于泛化测试
- ✅ Unseen Client 4: 819 样本用于泛化测试
- ✅ Unseen Client 5: 439 样本用于泛化测试

---

## 3. GPU 并行验证 ✅

### 验证结果
```
✓ 4 张 GPU (0, 1, 2, 3) 正确并行执行
✓ 每张 GPU 独立识别为 NVIDIA GeForce RTX 4090
✓ 并行执行时间 ~10 秒（串行需要 ~20 秒）
```

### GPU 分配策略

| GPU | 方法数量 | 方法列表 |
|-----|---------|---------|
| **GPU 0** | 4 个 | Zero-shot CLIP, PromptFL, FedCLIP, FedAvg-LoRA |
| **GPU 1** | 4 个 | FedAvg+Full-FT, FedOTP, FACMIC, FedSA-LoRA |
| **GPU 2** | 4 个 | FedAPT, CLIP-Adapter, FFA-LoRA, LP++ |
| **GPU 3** | 2 个 | BitFit, Last-K Blocks |

### 并行机制
- 每个方法在后台独立运行（`&` 符号）
- 使用 `CUDA_VISIBLE_DEVICES` 指定 GPU
- 脚本使用 `wait` 等待所有任务完成
- 同一 GPU 上的方法顺序执行，不同 GPU 上的方法并行执行

---

## 4. 增量结果保存验证 ✅

### 功能实现

#### 4.1 单次实验结果保存
每完成一次 Leave-One-Out 实验（unseen client 0-5），自动保存结果到：
```
./cks_isic/<method>_<model>_unseen<0-5>_seed<seed>_result.txt
```

**文件内容示例**:
```
Fed-ISIC2019 Leave-One-Out Experiment Result
================================================================================
Algorithm: fedavglora
Model: biomedclip_lora
Unseen Client: 0
Seed: 0
Best Epoch: 250

Metrics:
--------------------------------------------------------------------------------
A_G (Global):        0.6926
A_P (Personalized):  0.6926
A_U (Unseen):        0.4824
O (Overall):         0.6225
================================================================================
```

#### 4.2 最终平均结果保存
完成所有 6 次实验后，自动保存平均结果到：
```
./cks_isic/<method>_<model>_final_results_seed<seed>.txt
```

**文件内容示例**:
```
Fed-ISIC2019 Leave-One-Out Evaluation Results
================================================================================
Algorithm: fedavglora
Model: biomedclip_lora
Seed: 0
Iterations: 300
Learning rate: 0.001
Batch size: 32

Per-experiment results:
--------------------------------------------------------------------------------
Unseen Client 0: A_G=0.6926 | A_P=0.6926 | A_U=0.4824 | O=0.6225
Unseen Client 1: A_G=0.7123 | A_P=0.7145 | A_U=0.5012 | O=0.6427
...

Average metrics:
--------------------------------------------------------------------------------
A_G (Global):        0.7204 ± 0.0038
A_P (Personalized):  0.7424 ± 0.0038
A_U (Unseen):        0.7051 ± 0.0115
O (Overall):         0.7226 ± 0.0021
```

#### 4.3 手动查看当前结果
在实验进行中的任何时候，可以运行：
```bash
python3 view_results.py
```

**输出示例**:
```
========================================================================================================================
Fed-ISIC2019 Benchmark Results - 2026-05-12 22:04:42
========================================================================================================================

Progress: 24/84 runs (28.6%)
Completed Methods: 2/14 (14.3%)

========================================================================================================================
Method               Progress     A_G                A_P                A_U                O                  Status    
------------------------------------------------------------------------------------------------------------------------
FedAvg-LoRA          3/6          0.6926 (3)         0.6926 (3)         0.4824 (3)         0.6225 (3)         ⏳ RUNNING 
  └─ Unseen 0                     0.6926             0.6926             0.4824             0.6225            
  └─ Unseen 1                     0.7123             0.7145             0.5012             0.6427            
  └─ Unseen 2                     0.7089             0.7112             0.4956             0.6386            
FedSA-LoRA           6/6          0.7250±0.0035      0.7450±0.0035      0.7100±0.0110      0.7267±0.0020      ✓ DONE    
...
```

#### 4.4 自动生成最终表格
实验全部完成后，运行：
```bash
python3 collect_isic_results.py
```

生成完整的 Markdown 表格：`results_isic_summary.md`

---

## 使用流程

### 1. 启动 Benchmark
```bash
cd /public/qky/fed/PersonalizedFL
mkdir -p ./logs_isic
nohup bash run_isic_benchmark.sh > ./logs_isic/_master.log 2>&1 &
```

### 2. 实时监控进度
```bash
# 方法 1: 使用进度监控（实时刷新）
python3 monitor_progress.py

# 方法 2: 查看当前结果（手动刷新）
python3 view_results.py

# 方法 3: 查看日志
tail -f ./logs_isic/_master.log
tail -f ./logs_isic/fedavglora.log
```

### 3. 手动添加已完成方法到表格
在实验进行中，随时运行：
```bash
python3 view_results.py
```

这会：
- 显示所有已完成的单次实验结果
- 显示部分完成方法的当前平均值
- 显示已完成方法的最终平均值 ± 标准差
- 生成 Markdown 表格：`results_current.md`

### 4. 实验完成后生成最终表格
```bash
python3 collect_isic_results.py
cat results_isic_summary.md
```

---

## 文件结构

```
/public/qky/fed/PersonalizedFL/
├── run_isic_benchmark.sh              # 主执行脚本（4 GPU 并行）
├── main_leave_one_out.py              # Leave-One-Out 训练脚本（已修改，支持增量保存）
├── monitor_progress.py                # 实时进度监控（自动刷新）
├── view_results.py                    # 查看当前结果（手动刷新，生成表格）
├── collect_isic_results.py            # 收集最终结果（实验完成后）
│
├── cks_isic/                          # 检查点和结果目录
│   ├── fedavglora_biomedclip_lora_unseen0_seed0.pth              # 模型检查点
│   ├── fedavglora_biomedclip_lora_unseen0_seed0_result.txt       # 单次实验结果 ✨ 新增
│   ├── fedavglora_biomedclip_lora_unseen1_seed0_result.txt       # 单次实验结果 ✨ 新增
│   ├── ...
│   ├── fedavglora_biomedclip_lora_final_results_seed0.txt        # 最终平均结果
│   └── ...
│
├── logs_isic/                         # 日志目录
│   ├── _master.log                    # 主日志
│   ├── fedavglora.log                 # 各方法日志
│   └── ...
│
├── results_current.md                 # 当前结果表格（手动生成）✨ 新增
└── results_isic_summary.md            # 最终结果表格（自动生成）
```

---

## 验证脚本

以下脚本可用于验证系统：

1. **verify_methods.py** - 验证 14 个方法配置
2. **verify_data.py** - 验证数据加载
3. **test_parallel_gpu.sh** - 验证 4 GPU 并行
4. **test_components.py** - 综合组件测试

---

## 预期时间

- **单次 Leave-One-Out 实验**: ~30-60 分钟（300 迭代）
- **单个方法（6 次）**: ~3-6 小时
- **完整 Benchmark（4 GPU 并行）**: ~6-12 小时
- **总实验数**: 84 个（14 方法 × 6 轮）

---

## 注意事项

### 1. Zero-shot CLIP 方法
- 需要从 HuggingFace 下载模型
- 如果网络不可达会失败
- 可以跳过此方法，其他 13 个方法都可以正常运行

### 2. 磁盘空间
- 每个检查点约 2-3 GB
- 84 个实验约需 170-250 GB
- 确保有足够的磁盘空间

### 3. 结果文件
- 单次实验结果文件很小（~1 KB）
- 可以随时查看而不影响训练
- 支持实验进行中手动生成表格

---

## 总结

✅ **所有验证通过，系统完全就绪！**

- ✅ 14 个微调方法配置正确
- ✅ Fed-ISIC2019 数据加载正确（6 客户端，70/10/20 划分）
- ✅ 4 GPU 并行配置正确
- ✅ 增量结果保存功能实现
- ✅ 支持实验进行中手动查看结果
- ✅ 自动生成最终表格

**可以开始运行完整的 Benchmark 实验！**

---

## 快速命令参考

```bash
# 启动 benchmark
nohup bash run_isic_benchmark.sh > ./logs_isic/_master.log 2>&1 &

# 实时监控（自动刷新）
python3 monitor_progress.py

# 查看当前结果（手动刷新，生成表格）
python3 view_results.py

# 查看日志
tail -f ./logs_isic/_master.log

# 监控 GPU
watch -n 2 nvidia-smi

# 实验完成后收集结果
python3 collect_isic_results.py
cat results_isic_summary.md
```
