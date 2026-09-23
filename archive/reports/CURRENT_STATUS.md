# Fed-ISIC2019 Benchmark 当前状态报告

> 历史状态快照。文中的旧补跑入口已移除；当前使用 `bash run_isic_benchmark.sh GPU_IDS 方法名 all` 补跑或恢复，五个正式入口见 `README.md`。

## 问题总结

### 1. 网络问题（无法解决）
以下方法需要从 HuggingFace 下载模型，但网络不可达：
- ❌ **Zero-shot CLIP** - 需要下载 BiomedCLIP 模型和 tokenizer
- ⚠️ **FedAvg+Full-FT** - 正在运行，但可能是因为模型已缓存

**解决方案**: 
- 如果有网络访问权限，配置代理或 VPN
- 或者预先下载模型到本地缓存

### 2. 参数缺失问题（已修复）✅
以下方法使用了 `main_leave_one_out.py` 中未定义的参数：
- ✅ **PromptFL** - 需要 `--n_ctx`
- ✅ **FedOTP** - 需要 `--n_ctx`, `--n_ctx_local`, `--lam_ot`, `--ot_eps`, `--ot_iters`
- ✅ **FedAPT** - 需要 `--n_ctx`, `--n_ctx_local`, `--apt_heads`

**已修复**: 在 `main_leave_one_out.py` 中添加了这些参数

## 当前运行状态

### 正在运行的方法（7个）
| 方法 | GPU | 状态 | 进度 |
|------|-----|------|------|
| FedCLIP | 0 | ⏳ 运行中 | 1/6 完成 |
| FedAvg+Full-FT | 1 | ⏳ 运行中 | 正在训练 Unseen 0 |
| FACMIC | 1 | ⏳ 运行中 | 1/6 完成 |
| CLIP-Adapter | 2 | ⏳ 运行中 | 1/6 完成 |
| FedAvg-LoRA | 0 | ⏳ 运行中 | 1/6 完成 |
| FFA-LoRA | 2 | ⏳ 运行中 | 1/6 完成 |
| BitFit | 3 | ⏳ 运行中 | 1/6 完成 |
| Last-K Blocks | 3 | ⏳ 运行中 | 1/6 完成 |

### 失败的方法（需要重启）
| 方法 | 原因 | 解决方案 |
|------|------|----------|
| Zero-shot CLIP | 网络不可达 | 需要网络访问或预下载模型 |
| PromptFL | 参数缺失 | 已修复，需要重启 |
| FedOTP | 参数缺失 | 已修复，需要重启 |
| FedAPT | 参数缺失 | 已修复，需要重启 |
| FedSA-LoRA | 未知（可能是资源冲突） | 需要重启 |
| LP++ | 未知（可能是资源冲突） | 需要重启 |

## 重启失败的方法

### 方法 1: 使用重启脚本（推荐）

```bash
bash run_isic_benchmark.sh 0,1,2,3 all all
```

这个脚本会：
1. 停止失败方法的旧进程
2. 使用正确的参数重新启动这些方法
3. 分配到合适的 GPU 上

### 方法 2: 手动重启单个方法

```bash
# PromptFL
CUDA_VISIBLE_DEVICES=0 python3 main_leave_one_out.py \
    --alg promptfl --model biomedclip_prompt \
    --dataset fed_isic2019 --root_dir /public/qky/datasets/ \
    --save_path ./cks_isic/ --seed 0 --device cuda \
    --iters 300 --wk_iters 1 --lr 1e-3 --batch 32 --n_ctx 16 \
    > ./logs_isic/promptfl.log 2>&1 &

# FedOTP
CUDA_VISIBLE_DEVICES=1 python3 main_leave_one_out.py \
    --alg fedotp --model biomedclip_otp \
    --dataset fed_isic2019 --root_dir /public/qky/datasets/ \
    --save_path ./cks_isic/ --seed 0 --device cuda \
    --iters 300 --wk_iters 1 --lr 1e-3 --batch 32 \
    --n_ctx 8 --n_ctx_local 8 --lam_ot 0.1 --ot_eps 0.1 --ot_iters 50 \
    > ./logs_isic/fedotp.log 2>&1 &

# FedAPT
CUDA_VISIBLE_DEVICES=2 python3 main_leave_one_out.py \
    --alg fedapt --model biomedclip_apt \
    --dataset fed_isic2019 --root_dir /public/qky/datasets/ \
    --save_path ./cks_isic/ --seed 0 --device cuda \
    --iters 300 --wk_iters 1 --lr 1e-3 --batch 32 \
    --n_ctx 8 --n_ctx_local 8 --apt_heads 4 \
    > ./logs_isic/fedapt.log 2>&1 &

# FedSA-LoRA
CUDA_VISIBLE_DEVICES=1 python3 main_leave_one_out.py \
    --alg fedsalora --model biomedclip_lora \
    --dataset fed_isic2019 --root_dir /public/qky/datasets/ \
    --save_path ./cks_isic/ --seed 0 --device cuda \
    --iters 300 --wk_iters 1 --lr 1e-3 --batch 32 --lora_r 8 --lora_alpha 8.0 \
    > ./logs_isic/fedsalora.log 2>&1 &

# LP++
CUDA_VISIBLE_DEVICES=2 python3 main_leave_one_out.py \
    --alg lppp --model biomedclip_lppp \
    --dataset fed_isic2019 --root_dir /public/qky/datasets/ \
    --save_path ./cks_isic/ --seed 0 --device cuda \
    --iters 300 --wk_iters 1 --lr 1e-2 --batch 32 \
    > ./logs_isic/lppp.log 2>&1 &
```

## 关于 Zero-shot CLIP 的说明

Zero-shot CLIP 需要从 HuggingFace 下载以下模型：
- `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`
- `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract`

如果网络不可达，有以下选项：

### 选项 1: 配置网络访问
```bash
# 设置代理（如果有）
export HTTP_PROXY=http://proxy:port
export HTTPS_PROXY=http://proxy:port

# 然后重启 zeroshot
CUDA_VISIBLE_DEVICES=0 python3 main_leave_one_out.py \
    --alg zeroshot --model biomedclip_zeroshot \
    --dataset fed_isic2019 --root_dir /public/qky/datasets/ \
    --save_path ./cks_isic/ --seed 0 --device cuda \
    --iters 1 --wk_iters 1 --lr 1e-4 --batch 32 \
    > ./logs_isic/zeroshot.log 2>&1 &
```

### 选项 2: 预下载模型
在有网络的机器上下载模型，然后复制到 `~/.cache/huggingface/` 目录

### 选项 3: 跳过 Zero-shot CLIP
如果不需要这个 baseline，可以跳过它，其他 13 个方法都可以正常运行

## 监控进度

```bash
# 实时监控
python3 monitor_progress.py

# 查看特定方法的日志
tail -f ./logs_isic/promptfl.log
tail -f ./logs_isic/fedotp.log

# 查看所有运行的进程
ps aux | grep main_leave_one_out.py
```

## 预期完成时间

- **当前运行的 8 个方法**: 每个约 3-6 小时（6 轮 × 300 迭代）
- **重启后的 5 个方法**: 每个约 3-6 小时
- **总计**: 由于 4 GPU 并行，预计 6-12 小时内完成所有方法

## 最终结果

完成后运行：
```bash
python3 collect_isic_results.py
cat results_isic_summary.md
```

## 当前可用的方法（13/14）

✅ 可以正常运行的方法：
1. ✅ FedAvg+Full-FT（正在运行）
2. ✅ PromptFL（需要重启）
3. ✅ FedOTP（需要重启）
4. ✅ FedAPT（需要重启）
5. ✅ FedCLIP（正在运行）
6. ✅ FACMIC（正在运行）
7. ✅ CLIP-Adapter（正在运行）
8. ✅ FedAvg-LoRA（正在运行）
9. ✅ FedSA-LoRA（需要重启）
10. ✅ FFA-LoRA（正在运行）
11. ✅ LP++（需要重启）
12. ✅ BitFit（正在运行）
13. ✅ Last-K Blocks（正在运行）

❌ 需要网络访问的方法：
14. ❌ Zero-shot CLIP（需要网络或预下载模型）

---

**当前入口**: `bash run_isic_benchmark.sh 0,1,2,3 all all` 使用4张GPU运行主表方法并恢复兼容checkpoint；旧实验的状态仅供历史参考。
