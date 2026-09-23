# Fed-ISIC2019 Benchmark 使用指南

当前启动入口、预算和输出目录见 [README.md](README.md#quick-start) 与 [BENCHMARK_PROTOCOL.md](BENCHMARK_PROTOCOL.md)。下文的旧日志路径、性能结果及容量估算保留作历史参考。

## 快速开始

### 1. 启动完整 Benchmark

```bash
# 在项目根目录执行，并激活所需Python环境

# 创建日志目录
mkdir -p ./CLIP_v3/ISIC/logs

# 启动 benchmark（4 GPU 并行，后台运行）
nohup bash run_isic_benchmark.sh 0,1,2,3 all all > ./CLIP_v3/ISIC/logs/_master.log 2>&1 &
```

### 2. 实时监控进度

```bash
# 方法 1: 使用进度监控脚本（推荐）
python3 monitor_progress.py

# 方法 2: 每 5 秒自动刷新
python3 monitor_progress.py --interval 5

# 方法 3: 只查看一次当前状态
python3 monitor_progress.py --once
```

### 3. 查看日志

```bash
# 查看主日志
tail -f ./logs_isic/_master.log

# 查看特定方法的日志
tail -f ./logs_isic/fedavglora.log
tail -f ./logs_isic/fedsalora.log

# 查看所有日志文件
ls -lh ./logs_isic/
```

### 4. 监控系统资源

```bash
# 监控 GPU 使用情况
watch -n 2 nvidia-smi

# 查看运行的进程
ps aux | grep main_leave_one_out.py

# 查看进程数量
ps aux | grep main_leave_one_out.py | grep -v grep | wc -l
```

### 5. 收集结果

```bash
# 等待所有实验完成后，运行结果收集脚本
python3 collect_isic_results.py

# 查看 Markdown 格式的结果
cat results_isic_summary.md

# 查看特定方法的详细结果
cat ./cks_isic/fedavglora_*_final_results_seed0.txt
```

---

## 进度监控界面说明

### 监控界面示例

```
========================================================================================================================
Fed-ISIC2019 Benchmark Progress Monitor - 2026-05-12 21:40:02
========================================================================================================================

Overall Progress: 24/84 runs (28.6%)
Completed Methods: 2/14 (14.3%)

[██████████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░] 24/84

========================================================================================================================
Method               Progress        A_G          A_P          A_U          O            Status         
------------------------------------------------------------------------------------------------------------------------
Zero-shot CLIP       6/6             0.6234±0.0050 0.6234±0.0050 0.5891±0.0100 0.6120±0.0067 ✓ COMPLETED    
FedAvg+Full-FT       6/6             0.7123±0.0040 0.7345±0.0040 0.6987±0.0120 0.7152±0.0067 ✓ COMPLETED    
PromptFL             3/6             -            -            -            -            ⏳ RUNNING      
  └─ Unseen 0:                    0.7234       0.7456       0.6891       0.7194      
  └─ Unseen 1:                    0.7189       0.7401       0.7023       0.7204      
  └─ Unseen 2:                    0.7267       0.7489       0.6945       0.7234      
FedOTP               0/6             -            -            -            -            ⏸ PENDING      
...
========================================================================================================================

Legend: ✓ COMPLETED | ⏳ RUNNING | ⏸ PENDING
```

### 字段说明

- **Method**: 方法名称
- **Progress**: 完成的 Leave-One-Out 轮数（x/6）
- **A_G**: 全局测试准确率（平均值 ± 标准差）
- **A_P**: 个性化测试准确率（平均值 ± 标准差）
- **A_U**: 泛化测试准确率（平均值 ± 标准差）
- **O**: 总体性能（平均值 ± 标准差）
- **Status**: 
  - ✓ COMPLETED: 6 轮全部完成
  - ⏳ RUNNING: 正在运行中
  - ⏸ PENDING: 尚未开始

### 进度条说明

```
[██████████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░] 24/84
```

- **█**: 已完成的实验
- **░**: 未完成的实验
- **24/84**: 已完成 24 个实验，总共 84 个（14 方法 × 6 轮）

---

## 实验配置

### 14 个方法 × 6 轮 Leave-One-Out = 84 个实验

| GPU | 方法数量 | 方法列表 |
|-----|---------|---------|
| **GPU 0** | 4 个 | Zero-shot CLIP, PromptFL, FedCLIP, FedAvg-LoRA |
| **GPU 1** | 4 个 | FedAvg+Full-FT, FedOTP, FACMIC, FedSA-LoRA |
| **GPU 2** | 4 个 | FedAPT, CLIP-Adapter, FFA-LoRA, LP++ |
| **GPU 3** | 2 个 | BitFit, Last-K Blocks |

### 每个方法的实验流程

1. **Unseen Client 0**: 训练 5 个客户端（1-5），测试客户端 0
2. **Unseen Client 1**: 训练 5 个客户端（0,2-5），测试客户端 1
3. **Unseen Client 2**: 训练 5 个客户端（0-1,3-5），测试客户端 2
4. **Unseen Client 3**: 训练 5 个客户端（0-2,4-5），测试客户端 3
5. **Unseen Client 4**: 训练 5 个客户端（0-3,5），测试客户端 4
6. **Unseen Client 5**: 训练 5 个客户端（0-4），测试客户端 5

### 预期时间

- **单个 Leave-One-Out 实验**: ~30-60 分钟（300 迭代）
- **单个方法（6 轮）**: ~3-6 小时
- **完整 Benchmark（4 GPU 并行）**: ~6-12 小时

---

## 输出文件结构

```
/public/qky/fed/PersonalizedFL/
├── cks_isic/                                    # 检查点目录
│   ├── fedavglora_biomedclip_lora_unseen0_seed0.pth
│   ├── fedavglora_biomedclip_lora_unseen1_seed0.pth
│   ├── ...
│   ├── fedavglora_biomedclip_lora_unseen5_seed0.pth
│   ├── fedavglora_biomedclip_lora_final_results_seed0.txt
│   ├── fedsalora_biomedclip_lora_unseen0_seed0.pth
│   └── ...
├── logs_isic/                                   # 日志目录
│   ├── _master.log                              # 主日志
│   ├── fedavglora.log                           # 各方法日志
│   ├── fedsalora.log
│   └── ...
└── results_isic_summary.md                      # 最终结果表格
```

---

## 常见问题

### Q1: 如何停止运行中的实验？

```bash
# 查找所有运行的进程
ps aux | grep main_leave_one_out.py

# 停止所有实验
pkill -f main_leave_one_out.py

# 或者停止特定 PID
kill <PID>
```

### Q2: 如何重新运行某个方法？

```bash
# 删除该方法的检查点和日志
rm ./cks_isic/fedavglora_*
rm ./logs_isic/fedavglora.log

# 单独运行该方法
python3 main_leave_one_out.py \
    --alg fedavglora \
    --model biomedclip_lora \
    --dataset fed_isic2019 \
    --root_dir /public/qky/datasets/ \
    --save_path ./cks_isic/ \
    --lr 1e-3 \
    --batch 32 \
    --iters 300 \
    --wk_iters 1 \
    --lora_r 8 \
    --lora_alpha 8.0 \
    --seed 0 \
    --device cuda
```

### Q3: 如何查看某个方法的当前进度？

```bash
# 方法 1: 使用监控脚本
python3 monitor_progress.py --once

# 方法 2: 查看日志文件
tail -100 ./logs_isic/fedavglora.log

# 方法 3: 查看检查点文件
ls -lh ./cks_isic/fedavglora_*
```

### Q4: 如何只运行部分方法？

通过统一入口的第二个参数指定方法，第三个参数指定留出客户端：

```bash
# GPU 0运行FedAvg-LoRA全部折；重复调用即可续训
bash run_isic_benchmark.sh 0 fedavglora all
# GPU 1只运行留出客户端2这一折
bash run_isic_benchmark.sh 1 fedavglora 2
# 查看所有方法名
bash run_isic_benchmark.sh --help
```

### Q5: 磁盘空间不足怎么办？

每个检查点约 2-3 GB，84 个实验约需 170-250 GB。

```bash
# 查看磁盘使用情况
df -h

# 查看检查点目录大小
du -sh ./cks_isic/

# 删除不需要的检查点（保留 final_results 文件）
find ./cks_isic/ -name "*.pth" -delete
```

---

## 高级用法

### 自定义监控间隔

```bash
# 每 30 秒更新一次
python3 monitor_progress.py --interval 30

# 每 2 秒更新一次（快速刷新）
python3 monitor_progress.py --interval 2
```

### 监控特定目录

```bash
python3 monitor_progress.py \
    --save_path ./custom_cks/ \
    --log_dir ./custom_logs/ \
    --seed 42
```

### 后台运行监控并保存日志

```bash
# 监控输出保存到文件
python3 monitor_progress.py --interval 60 > monitor.log 2>&1 &

# 查看监控日志
tail -f monitor.log
```

---

## 快速命令参考

```bash
# 启动 benchmark
nohup bash run_isic_benchmark.sh > ./logs_isic/_master.log 2>&1 &

# 实时监控进度
python3 monitor_progress.py

# 查看主日志
tail -f ./logs_isic/_master.log

# 监控 GPU
watch -n 2 nvidia-smi

# 查看运行进程
ps aux | grep main_leave_one_out.py

# 收集结果
python3 collect_isic_results.py

# 查看结果
cat results_isic_summary.md
```

---

## 测试脚本

### 测试组件

```bash
python3 test_components.py
```

### 测试 4 GPU 并行

```bash
bash test_parallel_gpu.sh
```

### 快速测试单个方法（10 迭代）

```bash
python3 main_leave_one_out.py \
    --alg fedavglora \
    --model biomedclip_lora \
    --dataset fed_isic2019 \
    --root_dir /public/qky/datasets/ \
    --save_path ./cks_isic_test/ \
    --lr 1e-3 \
    --batch 32 \
    --iters 10 \
    --wk_iters 1 \
    --seed 0 \
    --device cuda
```

---

## 联系与支持

如有问题，请查看：
- `TEST_REPORT.md` - 测试报告
- `LEAVE_ONE_OUT_README.md` - Leave-One-Out 实验说明
- 日志文件：`./logs_isic/*.log`
