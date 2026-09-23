# Fed-ISIC2019 Leave-One-Out 实验说明

当前统一协议见 [BENCHMARK_PROTOCOL.md](BENCHMARK_PROTOCOL.md)：最大200轮、每轮1个本地epoch、batch=32；以验证X严格最大选模，独立早停阈值，效率统计到实际停止轮。

## 修改内容总结

### 1. 数据集划分修改

**文件**: `datautil/prepare_data.py`

**修改点**:
- **客户端数量**: 从 5 个改为 6 个（不再合并 center 4 和 5）
  ```python
  # 原来: ISIC_CENTER_TO_CLIENT = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 4}
  # 修改后: ISIC_CENTER_TO_CLIENT = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5}
  ```

- **数据划分**: 70% 训练集，10% 验证集，20% 测试集
  - 原始数据集: 80% train, 20% test
  - 从 80% train 中划分: 87.5% 作为最终训练集，12.5% 作为验证集
  - 最终比例: 70% train (0.8 × 0.875), 10% val (0.8 × 0.125), 20% test

- **留一域法支持**:
  - 添加 `args.unseen_client` 参数指定泛化端
  - 泛化端的所有数据（train + test）用于泛化测试
  - 泛化端不参与训练

### 2. 评估逻辑修改

**文件**: `util/evalandprint.py`

**评估指标**:
- **A_G (全局测试)**: 全局模型在所有参与训练的客户端测试集上的平均BACC
- **A_P (个性化测试)**: 本地模型在本地测试集上的BACC平均值
- **A_U (泛化测试)**: 全局模型在泛化端（未参与训练的客户端）所有数据上的BACC
- **O (总体性能)**: O = (A_G + A_P + A_U) / 3

**修改点**:
- A_U 使用泛化端的所有数据（train + test），而非仅测试集
- 自动过滤泛化端，只在参与训练的客户端上计算 A_G 和 A_P

### 3. 新增留一域法训练脚本

**文件**: `main_leave_one_out.py`

**功能**:
- 自动运行 6 次实验，每次留一个客户端作为泛化端
- 每次实验独立训练和评估
- 最终计算 6 次实验的平均指标和标准差

**输出**:
- 每次实验的检查点: `CLIP_v3/ISIC/{alg}_{model}_unseen{i}_seed{seed}.pth`
- 最终结果文件: `CLIP_v3/ISIC/{alg}_{model}_final_results_seed{seed}.txt`

---

## 使用方法

### 方法 1: 使用便捷脚本

```bash
# 基本用法：GPU列表、方法、留出客户端；省略时分别为可见GPU/0、all、all
bash run_isic_benchmark.sh 0,1 all all

# 单方法全部折 / 单方法单折；重跑相同命令会恢复兼容checkpoint
bash run_isic_benchmark.sh 0 fedavglora all
bash run_isic_benchmark.sh 0 ffalora 2
bash run_isic_benchmark.sh 0 lppp all
bash run_isic_benchmark.sh 0 bitfit all
bash run_isic_benchmark.sh 0 lastkblocks all
```

GDR、Camelyon17、COVID-XR 分别使用 `run_gdr_benchmark.sh`、`run_camelyon17_benchmark.sh`、`run_covidxr_benchmark.sh`，参数接口相同。`all` 对应主表14方法，`extended` 加上7个扩展方法。环境路径用 `CLIP_DATA_ROOT`、`CLIP_PYTHON`、`CLIP_SAVE_DIR` 配置，随机种子用 `CLIP_SEED` 配置；不需要修改脚本队列。

### 方法 2: 直接运行 Python 脚本

```bash
python3 main_leave_one_out.py \
    --alg fedavglora \
    --model biomedclip_lora \
    --dataset fed_isic2019 \
    --root_dir /public/qky/datasets/ \
    --save_path ./CLIP_v3/ISIC/ \
    --lr 1e-3 \
    --batch 32 \
    --iters 200 \
    --wk_iters 1 \
    --lora_r 8 \
    --lora_alpha 8.0 \
    --seed 0 \
    --device cuda
```

---

## 支持的算法和模型

### LoRA 系列
- **FedAvg-LoRA**: `--alg fedavglora --model biomedclip_lora`
- **FedSA-LoRA**: `--alg fedsalora --model biomedclip_lora`
- **FFA-LoRA**: `--alg ffalora --model biomedclip_ffalora`

### 其他方法
- **LP++**: `--alg lppp --model biomedclip_lppp`
- **BitFit**: `--alg bitfit --model biomedclip_bitfit`
- **Last-K Blocks**: `--alg lastkblocks --model biomedclip_lastkblocks --last_k 4`

---

## 数据集统计

### 6 个客户端的数据分布

| Client | Train (原始) | Test (原始) | Train (70%) | Val (10%) | Test (20%) |
|--------|-------------|-------------|-------------|-----------|------------|
| 0      | 9,930       | 2,483       | 8,689       | 1,241     | 2,483      |
| 1      | 3,163       | 791         | 2,768       | 395       | 791        |
| 2      | 2,691       | 672         | 2,355       | 336       | 672        |
| 3      | 1,807       | 452         | 1,581       | 226       | 452        |
| 4      | 655         | 164         | 573         | 82        | 164        |
| 5      | 351         | 88          | 307         | 44        | 88         |
| **总计** | **18,597** | **4,650**   | **16,273**  | **2,324** | **4,650**  |

### 留一域法实验配置

每次实验:
- **参与训练**: 5 个客户端
- **泛化端**: 1 个客户端（所有数据用于测试）
- **总实验次数**: 6 次

---

## 输出结果示例

### 终端输出

```
================================================================================
FINAL RESULTS - Average over 6 Leave-One-Out Experiments
================================================================================

Per-experiment results:
--------------------------------------------------------------------------------
Unseen Client 0: A_G=0.7234 | A_P=0.7456 | A_U=0.6891 | O=0.7194
Unseen Client 1: A_G=0.7189 | A_P=0.7401 | A_U=0.7023 | O=0.7204
Unseen Client 2: A_G=0.7267 | A_P=0.7489 | A_U=0.6945 | O=0.7234
Unseen Client 3: A_G=0.7201 | A_P=0.7423 | A_U=0.7089 | O=0.7238
Unseen Client 4: A_G=0.7178 | A_P=0.7398 | A_U=0.7156 | O=0.7244
Unseen Client 5: A_G=0.7156 | A_P=0.7376 | A_U=0.7201 | O=0.7244

--------------------------------------------------------------------------------
Average metrics:
--------------------------------------------------------------------------------
A_G (Global):        0.7204 ± 0.0038
A_P (Personalized):  0.7424 ± 0.0038
A_U (Unseen):        0.7051 ± 0.0115
O (Overall):         0.7226 ± 0.0021
================================================================================
```

### 保存的文件

1. **每次实验的检查点** (6 个文件):
   - `CLIP_v3/ISIC/fedavglora_biomedclip_lora_unseen0_seed0.pth`
   - `CLIP_v3/ISIC/fedavglora_biomedclip_lora_unseen1_seed0.pth`
   - ...
   - `CLIP_v3/ISIC/fedavglora_biomedclip_lora_unseen5_seed0.pth`

2. **最终结果文件**:
   - `CLIP_v3/ISIC/fedavglora_biomedclip_lora_final_results_seed0.txt`

---

## 评估指标说明

### A_G (全局测试准确率)
- **定义**: 全局模型在所有参与训练的客户端测试集上的平均BACC
- **计算**: 对每个参与训练的客户端，用全局模型在其测试集上评估，然后取平均
- **意义**: 衡量全局模型的泛化能力

### A_P (个性化测试准确率)
- **定义**: 本地模型在本地测试集上的BACC平均值
- **计算**: 对每个参与训练的客户端，用其本地模型在其测试集上评估，然后取平均
- **意义**: 衡量个性化模型的性能

### A_U (泛化测试准确率)
- **定义**: 全局模型在泛化端（未参与训练的客户端）所有数据上的BACC
- **计算**: 用全局模型在泛化端的所有数据（train + test）上评估
- **意义**: 衡量模型对完全未见过的客户端的泛化能力

### O (总体性能)
- **定义**: O = (A_G + A_P + A_U) / 3
- **意义**: 综合评估模型的全局性能、个性化能力和泛化能力

---

## 注意事项

1. **训练时间**: 6 次完整实验需要较长时间，建议使用 GPU 加速

2. **内存占用**: 每次实验会保存模型检查点，注意磁盘空间

3. **随机种子**: 使用相同的 seed 可以复现结果

4. **超参数调整**: 不同方法可使用不同学习率；主benchmark统一最大200轮、每轮1个本地epoch

5. **数据加载**: 确保数据集路径正确 (`/public/qky/datasets/fed-isic2019/`)

---

## 与原始实现的对比

| 特性 | 原始实现 | 修改后实现 |
|------|---------|-----------|
| 客户端数量 | 5 (合并 center 4 和 5) | 6 (独立) |
| 数据划分 | 90% train, 10% val, 20% test | 70% train, 10% val, 20% test |
| 评估方式 | 单次训练 | 留一域法 (6 次) |
| A_U 计算 | 测试集 | 所有数据 (train + test) |
| 最终指标 | 单次结果 | 6 次平均 ± 标准差 |

---

## 故障排除

### 问题 1: 数据加载失败
```
解决: 检查数据集路径是否正确
export ROOT_DIR=/public/qky/datasets/
```

### 问题 2: CUDA 内存不足
```
主benchmark固定每客户端batch=32。先检查显存中的其他模型和任务，选择足够显存的GPU。
若为调试临时减小batch，结果不属于统一benchmark协议。
```

### 问题 3: 训练时间过长
```
解决: 减少迭代次数
--iters 100  # 快速测试
```

---

## 引用

如果使用此代码，请引用相关论文：
- FedAvg-LoRA
- FedSA-LoRA
- FFA-LoRA
- LP++
- BitFit
- Fed-ISIC2019 数据集
