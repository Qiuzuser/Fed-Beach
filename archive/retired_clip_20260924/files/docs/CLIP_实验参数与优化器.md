# CLIP 实验：全部参数设置与优化器

Backbone 统一为 BiomedCLIP ViT-B/16（`hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`）。
评估协议：leave-one-out，指标 A_G / A_P / A_U / O。所有实验 `seed=0`、`batch=32`。

参数来源：
- 命令行参数 → `run_isic_benchmark.sh`、`run_gdr_benchmark.sh`、`run_camelyon17_benchmark.sh`、`run_covidxr_benchmark.sh`

> 本文表格保留历史参数快照；当前统一预算及使用方式以 [BENCHMARK_PROTOCOL.md](../BENCHMARK_PROTOCOL.md) 和项目根目录上述四个入口为准（200轮、1个本地epoch、batch 32）。旧补跑脚本已合并移除。

> 2026-09-23：FedAvg+LoRA已改用官方CLIP-LoRA的AdamW、lr=2e-4、r=2、alpha=1、dropout=0.25和逐步余弦退火；双塔全层Q/K/V，A/B按可见训练样本数分别聚合。下表SGD、r=8及旧注入位置仅为历史记录，当前实现详见[CLIP FedAvg+LoRA](CLIP_FedAvg_LoRA.md)。

> 2026-09-23：FedSA-LoRA四个CLIP入口统一为官方GLUE配方SGD lr=0.02、r=8、alpha=16、双塔dropout=0.05、alpha/r缩放；A样本加权聚合，B仅评估时做可见客户端算术平均。本地统一1 epoch。下表旧COVIDXR参数和旧wk=10已失效，当前配置与适配说明见[CLIP FedSA-LoRA](CLIP_FedSA_LoRA.md)。

> 2026-09-23：PromptFL已补齐官方1 epoch常数warmup和按本地epoch推进的cosine，并修正COVIDXR类别模板切换。SGD lr=0.001、momentum=0.9、wd=5e-4，16个通用Context；骨干完全冻结，ctx等权聚合。详细配置与适配见[CLIP PromptFL](CLIP_PromptFL.md)。

> 当前ISIC划分已更新：完整保留原始train，将原始test平分为validation/test，约80%/10%/10%。下表70%/10%/20%仅记录旧实验设置。

> 2026-09-24：FedSelect改为视觉Transformer Blocks原始参数的共享/私有划分，已移除Adapter。官方masked SGD lr=0.05，无momentum/wd/调度，每轮重建；保留私有完整1遍＋共享完整1遍的LocalAlt，每轮实际2次数据遍历，属于预算例外。下表旧lr=1e-3和逐batch轮换已失效，见[FedSelect复现说明](CLIP_FedSelect.md)。

> 2026-09-24：Selective Layer FT（`lastkblocks`）已改为官方 `pro` 动态客户端选层，SGD lr=0.01、momentum=0、wd=0，默认每客户端1块、λ=10、每轮全训练batch梯度探测。只允许视觉Transformer Blocks原始参数更新，包含块内LayerNorm，其余冻结。下表AdamW、末尾4块及lr=1e-4仅为历史记录；当前设置、代码修正及开销口径见[Selective Layer FT](CLIP_Selective_Layer_FT.md)。

- 优化器及其超参 → `alg/*.py`（**硬编码**，命令行只能改 `lr`）
- 未在脚本中显式给出的参数 → `main_leave_one_out.py` argparse 默认值

---

## 1. 优化器一览（硬编码于 `alg/*.py`）

| 范式 | 方法 | 优化器 | 超参（硬编码） | 代码位置 |
|---|---|---|---|---|
| Full-FT | fedavg | AdamW | `weight_decay=0.05`，**全部参数**可训练 | `alg/fedavg.py:15` |
| — | zeroshot | 无 | 不训练 | `alg/zeroshot.py` |
| — | lppp | SGD | `momentum=0.9`，lr 由数据特征值自动推导（忽略 `--lr`） | `alg/lppp.py:139` |
| LoRA | fedavglora | SGD | 无 momentum、无 weight_decay | `alg/fedavglora.py:31` |
| LoRA | fedsalora | SGD | 无 momentum、无 weight_decay | `alg/fedsalora.py:51` |
| LoRA | ffalora | SGD | 无 momentum、无 weight_decay | `alg/ffalora.py:31` |
| Adapter | clipadapter | Adam | `weight_decay=5e-4` | `alg/clipadapter.py:29` |
| Adapter | fedclip | Adam | **`lr=5e-5` 硬编码（忽略 `--lr`）**、`betas=(0.9,0.98)`、`eps=1e-6`、`wd=0.2` | `alg/fedclip.py:29` |
| Adapter | facmic | Adam | `betas=(0.9,0.98)`、`eps=1e-6`、`wd=0.02` | `alg/facmic.py:189` |
| Adapter | faaclip | Adam | `betas=(0.9,0.98)`、`eps=1e-6`、`wd=0.02`，两个 param group（fea_attn + domain_classifier） | `alg/faaclip.py:339` |
| Adapter | fedmedclip | AdamW | `betas=(0.9,0.98)`、`eps=1e-6`、`wd=0.02`；Full 变体额外一个 LocalMLP group（`lr=--lr_mlp`） | `alg/fedmedclip.py:138`, `:361` |
| Prompt | promptfl | SGD | `momentum=0.9`、`wd=5e-4` | `alg/promptfl.py:40` |
| Prompt | fedotp | SGD | `momentum=0.9`、`wd=5e-4` | `alg/fedotp.py:33` |
| Prompt | fedpgp | SGD | `momentum=0.9`、`wd=5e-4`、`dampening=0`、`nesterov=False` | `alg/fedpgp.py:168` |
| Prompt | fedapt | SGD | `momentum=0.9`、`wd=1e-5` | `alg/fedapt.py:74` |
| Prompt | fedtpg | SGD | `momentum=0.9`、`wd=--weight_decay`（默认 1e-4） | `alg/fedtpg.py:113` |
| Selective | bitfit | AdamW | 无 weight_decay，仅 bias 可训练 | `alg/bitfit.py:29` |
| Selective | lastkblocks | AdamW | 无 weight_decay，最后 K 个 block | `alg/lastkblocks.py:29` |
| Selective | surgicalft | Adam | `weight_decay=--weight_decay`；`auto_tune != none` 时按层分组不同 lr | `alg/surgicalft.py:133`, `:227` |
| Selective | fedselect | 自定义 `_MaskLocalAltSGD` | 交替 masked 更新（全局/局部参数轮流） | `alg/fedselect.py:137`, `:352` |

> **结论：优化器完全没有统一。** LoRA 三兄弟是裸 SGD，Prompt 类是 SGD+momentum，Adapter 类是 Adam/AdamW，Selective 类混用 AdamW/Adam/自定义。除 `lr` 外的所有优化器超参都写死在代码里，无法从命令行调整。

---

## 2. 各数据集的公共设置

| 数据集 | `--dataset` | 客户端数 | `iters` | `patience` | 划分 | 保存路径 |
|---|---|---|---|---|---|---|
| Fed-ISIC2019 | `fed_isic2019` | 6 | **100** | **无早停** | 官方 test 保留 + 官方 train 切 12.5% val → 70/10/20 | `./cks_isic/` |
| Fed-GDR | `fed_gdr` | 6 | 300 | **20** | 同上 → 70/10/20 | `./CLIP/GDR/` |
| Fed-Camelyon17 | `fed_camelyon17` | 5 | 300 | 3 | `metadata.csv` split 0/1，按 center 分客户端 → 70/10/20 | `./CLIP/Camelyon17/` |
| Fed-COVID-XR | `fed_covidxr` | 5 | 300 | 3 | QU/GZ 官方目录；Pakistani/RSNA/UMontreal 自划 80/10/10 | `./CLIP/COVIDX/` |

其他公共项：`seed=0`、`batch=32`、`device=cuda`、`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`；GDR/Camelyon17/COVIDX 使用 `--resume`。bash


---

## 3. 逐方法 × 逐数据集参数表

`—` 表示该数据集未跑此方法。`wk` = `--wk_iters`。

### Full-FT / 无训练 / 线性探针

| 方法 | model | ISIC | GDR | Camelyon17 | COVIDX |
|---|---|---|---|---|---|
| zeroshot | `biomedclip_zeroshot` | `iters=1, wk=1` | `iters=1, wk=1` | `iters=1, wk=1` | `iters=1, wk=1` |
| fedavg | `biomedclip` | `lr=1e-4, wk=1` | `lr=1e-4, wk=1` | `lr=1e-4, wk=1` | `lr=1e-4, wk=1` |
| lppp | `biomedclip_lppp` | 无 `--lr`（自动） | — | — | — |

### LoRA 范式

| 方法 | model | ISIC | GDR | Camelyon17 | COVIDX |
|---|---|---|---|---|---|
| fedavglora | `biomedclip_lora` | `lr=2e-2, wk=1, r=8, α=16.0` | `lr=2e-2, wk=10, r=8, α=16.0` | `lr=2e-2, wk=10, r=8, α=16.0` | **`lr=1e-3, wk=1, r=8, α=8.0`(默认)** |
| fedsalora | `biomedclip_lora` | `lr=2e-2, wk=1, r=8, α=16.0` | `lr=2e-2, wk=10, r=8, α=16.0` | `lr=2e-2, wk=10, r=8, α=16.0` | **`lr=1e-3, wk=1, r=8, α=8.0`(默认)** |
| ffalora | `biomedclip_ffalora` | `lr=2e-2, wk=1, r=8, α=8.0` | `lr=2e-1, wk=10, r=8, α=8.0` | `lr=2e-1, wk=10, r=8, α=8.0` | **`lr=1e-3, wk=1, r=8, α=8.0`(默认)** |

LoRA 注入位置：ViT 的 Q、V 投影。fedavglora 聚合 A+B；fedsalora 只聚合 A；ffalora 冻结 A、只训练并聚合 B。

### Adapter 范式

| 方法 | model | ISIC | GDR | Camelyon17 | COVIDX |
|---|---|---|---|---|---|
| clipadapter | `biomedclip_adapter` | `lr=3e-4, wk=1` | `lr=3e-4, wk=1` | — | `lr=3e-4, wk=1` |
| fedclip | `biomedclip_fedclip` | `iters=300, wk=1`（lr 被代码写死 5e-5） | `wk=1` | `wk=1` | `wk=1` |
| facmic | `biomedclip_facmic` | `lr=5e-5, wk=1` | `lr=5e-5, wk=1` | — | `lr=5e-5, wk=1` |
| faaclip | `biomedclip_faaclip` | — | — | `lr=5e-5, wk=1` | — |
| fedmedclip | `biomedclip_fedmedclip` | — | — | `lr=5e-4, wk=1` | — |

> fedclip 在 ISIC 里被单独设为 `iters=300`（其余方法 100），因为该数据集全局 `ITERS=100`。

### Prompt 范式

| 方法 | model | ISIC | GDR | Camelyon17 | COVIDX |
|---|---|---|---|---|---|
| promptfl | `biomedclip_prompt` | `lr=1e-3, wk=1, n_ctx=16` | `lr=1e-3, wk=1, n_ctx=16` | `lr=1e-3, wk=1, n_ctx=16` | `lr=1e-3, wk=1, n_ctx=16` |
| fedapt | `biomedclip_apt` | `lr=1e-2, wk=1, n_ctx=16` | `lr=1e-2, wk=1, n_ctx=16` | — | **`lr=1e-2, wk=1, n_ctx=4`** |
| fedotp | `biomedclip_otp` | `lr=1e-3, wk=1, n_ctx=16, ot_eps=0.1, ot_iters=100` | — | — | `lr=1e-3, wk=1, n_ctx=16`（`ot_eps=0.1, ot_iters=50` 默认） |
| fedpgp | `biomedclip_fedpgp` | — | — | `lr=1e-3, wk=1, n_ctx=16` | `lr=1e-3, wk=1, n_ctx=16` |
| fedtpg | `biomedclip_fedtpg` | — | — | `lr=3e-3, wk=1, n_ctx=16` | **`lr=1e-3, wk=1, n_ctx=4`** |

Prompt 类未显式指定的默认值：`n_ctx_local=8`、`ctx_init=None`、`lam_ot=0.1`、`apt_heads=4`、`d_ctx=1`、`prompt_depth=0`、`bottleneck=4`、`fedpgp_mu=1.0`、`fedpgp_temp=0.5`。

### Selective 范式

| 方法 | model | ISIC | GDR | Camelyon17 | COVIDX |
|---|---|---|---|---|---|
| bitfit | `biomedclip_bitfit` | `lr=1e-3, wk=1` | `lr=1e-3, wk=1` | `lr=1e-3, wk=1` | `lr=1e-3, wk=1` |
| lastkblocks | `biomedclip_lastkblocks` | `lr=1e-4, wk=1, last_k=4` | `lr=1e-4, wk=1, last_k=4` | `lr=1e-4, wk=1, last_k=4` | `lr=1e-4, wk=1, last_k=4` |
| fedselect | `biomedclip_fedselect` | — | — | `lr=1e-3, wk=1` | — |
| surgicalft | `biomedclip_surgicalft` | — | — | `lr=1e-3, wk=1` | — |

fedselect 默认值：`la_epochs=5`、`prune_percent=25`、`prune_target=80`、`lth_epoch_iters=3`。
surgicalft 默认值：`tune_option=last_n`、`n_blocks=4`、`auto_tune=none`、`weight_decay=1e-4`。

---

## 4. argparse 默认值全表（`main_leave_one_out.py`）

| 参数 | 默认 | 参数 | 默认 |
|---|---|---|---|
| `--lr` | 1e-3 | `--n_ctx` | 16 |
| `--batch` | 32 | `--n_ctx_local` | 8 |
| `--iters` | 300 | `--ctx_init` | None |
| `--wk_iters` | 1 | `--lam_ot` | 0.1 |
| `--lora_r` | 8 | `--ot_eps` | 0.1 |
| `--lora_alpha` | 8.0 | `--ot_iters` | 50 |
| `--last_k` | 4 | `--apt_heads` | 4 |
| `--d_ctx` | 1 | `--prompt_depth` | 0 |
| `--bottleneck` | 4 | `--fedpgp_mu` | 1.0 |
| `--fedpgp_temp` | 0.5 | `--la_epochs` | 5 |
| `--prune_percent` | 25 | `--prune_target` | 80 |
| `--lth_epoch_iters` | 3 | `--tune_option` | last_n |
| `--n_blocks` | 4 | `--auto_tune` | none |
| `--n_auto_batches` | 5 | `--weight_decay` | 1e-4 |
| `--lr_mlp` | 1e-4 | `--seed` | 0 |
| `--patience` | 0（0 = 不早停） | `--unseen_client_id` | -1 |

---

## 5. 影响公平比较的已知不一致

1. **COVIDX 的 LoRA 三兄弟与其他数据集不可比**：`lr` 1e-3 vs 2e-2/2e-1，`wk_iters` 1 vs 10，`lora_alpha` 8.0（默认，未显式传）vs 16.0。同一方法跨数据集换了三个超参。
2. **fedclip 的 `--lr` 无效**：`alg/fedclip.py:31` 写死 `lr=5e-5`，任何"统一学习率"方案都套不到它身上。
3. **ISIC 训练预算不同**：`iters=100` 且无早停，其余数据集 `iters=300` + patience 3/20。ISIC 的 fedclip 又被单独提到 300。
4. **`n_ctx` 不一致**：fedapt/fedtpg 在 COVIDX 用 4，其他数据集用 16 — 直接改变了可训练参数量。
5. **lppp 只在 ISIC 跑过**，且 lr 自动推导，无法纳入统一超参方案。
6. **方法覆盖不完整**：faaclip/fedmedclip/fedselect/surgicalft 只有 Camelyon17；fedotp 只有 ISIC 和 COVIDX；clipadapter/facmic 缺 Camelyon17。跨数据集的范式对比目前存在空洞。
