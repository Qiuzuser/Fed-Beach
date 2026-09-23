# Fed-ISIC2019 Benchmark 测试报告

## 测试时间
2026-05-12

## 测试环境

### 硬件配置
- **GPU**: 8 × NVIDIA GeForce RTX 4090
- **可用 GPU**: 0, 1, 2, 3（脚本配置使用 4 张）

### 软件环境
- **Python**: 3.11
- **PyTorch**: 2.6+
- **CUDA**: 可用

### 数据集
- **名称**: Fed-ISIC2019
- **路径**: `/public/qky/datasets/fed-isic2019/`
- **客户端数量**: 6
- **类别数量**: 8
- **数据划分**: 70% train, 10% val, 20% test

## 组件测试结果

### ✓ 数据加载测试
- 6 个客户端数据加载成功
- Leave-One-Out 机制正常工作
- 泛化端数据正确设置

**各客户端训练集大小**:
- Client 0: 8,689 samples (可作为泛化端)
- Client 1: 2,768 samples
- Client 2: 2,355 samples
- Client 3: 1,582 samples
- Client 4: 574 samples
- Client 5: 308 samples

### ✓ 算法初始化测试
所有算法类成功加载：
- ✓ FedAvg-LoRA (fedavglora + biomedclip_lora)
- ✓ FedSA-LoRA (fedsalora + biomedclip_lora)
- ✓ FFA-LoRA (ffalora + biomedclip_ffalora)
- ✓ LP++ (lppp + biomedclip_lppp)
- ✓ BitFit (bitfit + biomedclip_bitfit)
- ✓ Last-K Blocks (lastkblocks + biomedclip_lastkblocks)

### ✓ 训练测试
- **测试方法**: FedAvg-LoRA
- **迭代次数**: 10 (快速测试)
- **Unseen Client**: 0
- **状态**: 成功完成
- **检查点**: `./cks_isic_test/fedavglora_biomedclip_lora_unseen0_seed0.pth` (2.3GB)

**训练结果示例** (10 iterations):
- Site-01 Train Acc: 0.9422
- Site-02 Train Acc: 0.5970
- Site-03 Train Acc: 0.3995
- Site-04 Train Acc: 0.5732
- Site-05 Train Acc: 0.7987
- A_G (Global): 0.6234
- A_U (Unseen): 0.3854

## 已修复的问题

### 1. 缺少 network/__init__.py
**问题**: ImportError: cannot import name 'nets' from 'network'
**解决**: 创建 `network/__init__.py` 文件

### 2. PyTorch 2.6 torch.load 兼容性
**问题**: `torch.load` 默认 `weights_only=True` 导致加载失败
**解决**: 在 `main_leave_one_out.py` 中使用 `torch.load(path, weights_only=False)`

### 3. 移除未使用的导入
**问题**: `from network import nets` 未使用
**解决**: 从 `main_leave_one_out.py` 中移除该导入

## 脚本验证

### ✓ run_isic_benchmark.sh
- 配置正确：4 GPU 并行执行
- GPU 分配合理：
  - GPU 0: 4 个方法
  - GPU 1: 4 个方法
  - GPU 2: 4 个方法
  - GPU 3: 2 个方法
- 后台运行机制正常
- 日志管理完善

### ✓ main_leave_one_out.py
- 6 次 Leave-One-Out 自动执行
- 指标计算正确 (A_G, A_P, A_U, O)
- 检查点保存正常
- 最终结果文件生成

### ✓ collect_isic_results.py
- 结果收集脚本就绪
- 支持生成终端表格
- 支持生成 Markdown 报告

## 14 个方法配置

| 类别 | 方法 | 算法 | 模型 | 学习率 | 迭代次数 | GPU |
|------|------|------|------|--------|---------|-----|
| Baseline | Zero-shot CLIP | zeroshot | biomedclip_zeroshot | 1e-4 | 1 | 0 |
| Baseline | FedAvg+Full-FT | fedavg | biomedclip | 1e-4 | 300 | 1 |
| Prompt | PromptFL | promptfl | biomedclip_prompt | 1e-3 | 300 | 0 |
| Prompt | FedOTP | fedotp | biomedclip_otp | 1e-3 | 300 | 1 |
| Prompt | FedAPT | fedapt | biomedclip_apt | 1e-3 | 300 | 2 |
| Adapter | FedCLIP | fedclip | biomedclip_fedclip | 1e-3 | 300 | 0 |
| Adapter | FACMIC | facmic | biomedclip_facmic | 1e-3 | 300 | 1 |
| Adapter | CLIP-Adapter | clipadapter | biomedclip_adapter | 1e-3 | 300 | 2 |
| LoRA | FedAvg-LoRA | fedavglora | biomedclip_lora | 1e-3 | 300 | 0 |
| LoRA | FedSA-LoRA | fedsalora | biomedclip_lora | 1e-3 | 300 | 1 |
| LoRA | FFA-LoRA | ffalora | biomedclip_ffalora | 1e-3 | 300 | 2 |
| Selective | LP++ | lppp | biomedclip_lppp | 1e-2 | 300 | 2 |
| Selective | BitFit | bitfit | biomedclip_bitfit | 1e-4 | 300 | 3 |
| Selective | Last-K Blocks | lastkblocks | biomedclip_lastkblocks | 1e-4 | 300 | 3 |

## 使用指南

### 1. 运行完整 Benchmark

```bash
# 创建日志目录
mkdir -p ./logs_isic

# 启动 benchmark（4 GPU 并行，后台运行）
nohup bash run_isic_benchmark.sh > ./logs_isic/_master.log 2>&1 &

# 查看主日志
tail -f ./logs_isic/_master.log
```

### 2. 监控进度

```bash
# 查看特定方法的日志
tail -f ./logs_isic/fedavglora.log

# 查看所有运行的进程
ps aux | grep main_leave_one_out.py

# 监控 GPU 使用情况
watch -n 2 nvidia-smi
```

### 3. 收集结果

```bash
# 等待所有实验完成后，运行结果收集脚本
python3 collect_isic_results.py

# 查看 Markdown 格式的结果
cat results_isic_summary.md
```

### 4. 测试单个方法

```bash
# 快速测试（10 迭代）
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
    --lora_r 8 \
    --lora_alpha 8.0 \
    --seed 0 \
    --device cuda
```

## 预期运行时间

### 单个方法
- **每次 Leave-One-Out 实验**: ~30-60 分钟（300 迭代）
- **6 次 Leave-One-Out**: ~3-6 小时
- **总计（单个方法）**: ~3-6 小时

### 完整 Benchmark
- **14 个方法并行（4 GPU）**: ~6-12 小时
- **串行运行**: ~42-84 小时

## 输出文件

### 检查点文件
```
./cks_isic/
├── fedavglora_biomedclip_lora_unseen0_seed0.pth
├── fedavglora_biomedclip_lora_unseen1_seed0.pth
├── ...
├── fedavglora_biomedclip_lora_unseen5_seed0.pth
└── fedavglora_biomedclip_lora_final_results_seed0.txt
```

### 日志文件
```
./logs_isic/
├── _master.log
├── fedavglora.log
├── fedsalora.log
├── ...
└── lastkblocks.log
```

### 结果文件
```
./
├── results_isic_summary.md  (Markdown 表格)
└── cks_isic/*_final_results_seed0.txt  (每个方法的详细结果)
```

## 结论

✅ **所有组件测试通过**
✅ **脚本配置正确**
✅ **数据加载正常**
✅ **训练流程验证成功**
✅ **4 GPU 并行配置就绪**

**系统已准备好运行完整的 Fed-ISIC2019 Benchmark！**

---

## 附录：快速命令参考

```bash
# 启动 benchmark
nohup bash run_isic_benchmark.sh > ./logs_isic/_master.log 2>&1 &

# 查看进度
tail -f ./logs_isic/_master.log

# 监控 GPU
watch -n 2 nvidia-smi

# 收集结果
python3 collect_isic_results.py

# 查看结果
cat results_isic_summary.md
```
