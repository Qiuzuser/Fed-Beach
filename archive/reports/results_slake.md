# Fed-SLAKE VLM Benchmark Results

**Model**: LLaVA-Med 1.5 (Mistral-7B). The **CLIP vision encoder is always frozen**;
each method trains a different subset of the visual connector, LLM, prompts, prefixes, or adapters.
**Dataset**: SLAKE → 6 non-generalization clients (location × modality partition);
VQA-RAD → fixed generalization (unseen) client for A_U.
**Metric**: Exact-match accuracy (normalised lowercase). **Precision**: bf16. **Seed**: 0.

## Data split

| Split | Samples |
|---|---:|
| Train (6 clients, used for federated training) | 4888 |
| Val   (6 clients, model selection / early stop) | 1053 |
| Test  (6 clients, A_G / A_P)                     | 1052 |
| VQA-RAD unseen (A_U, generalization client)      | 2244 |

## Client partition (SLAKE — 6 non-generalization clients)

| Client | Description | Train | Val | Test |
|---|---|---:|---:|---:|
| C0 | Chest X-Ray (Lung + X-Ray) | 1423 | 338 | 361 |
| C1 | Abdomen CT | 1263 | 247 | 287 |
| C2 | Neuro MRI (Brain/Brain_Tissue + MRI) | 855 | 184 | 193 |
| C3 | Chest CT (Lung/Chest* + CT) | 505 | 97 | 59 |
| C4 | Abdomen-Pelvic (Abdomen+MRI, Pelvic+CT) | 465 | 91 | 73 |
| C5 | Head-Neck CT (Brain_Tissue/Brain_Face/Neck + CT) | 377 | 96 | 79 |
| **Total** | | **4888** | **1053** | **1052** |

## Single-run results（旧 `./VLM/` 协议）

> 以下数值是已有旧实验结果，checkpoint 由每客户端最多 60 个 validation 样本的个性化验证均值选择；它们不是修复后完整 `G_val/P_val/X_val` 协议的结果。
> **Local training**: most methods use `wk_iters=0` (one full local epoch per round).
> The completed FedAvg and LLM-Adapters result artifacts record `wk_iters=30` (30 mini-batches per round).
> `-` = still running, interim best shown in parentheses.

| Method | A_G | A_P | A_U | O |
|---|---:|---:|---:|---:|
| **— Baselines —** | | | | |
| Zero-shot LLaVA-Med | 0.0000 | 0.0000 | 0.0508 | 0.0169 |
| FedAvg + Full-FT | 0.7343 | 0.7343 | 0.2803 | 0.5830 |
| **— LoRA —** | | | | |
| FedLoRA | 0.8033 | 0.8033 | 0.3614 | 0.6560 |
| FedSA-LoRA | 0.5556 | 0.8204 | 0.3619 | 0.5793 |
| FFA-LoRA | 0.6742 | 0.7949 | 0.3757 | 0.6149 |
| **— Additive · Prompt —** | | | | |
| PromptFL | 0.7549 | 0.7549 | 0.3761 | 0.6286 |
| FedPepTAO (no pers., all-32) | 0.8040 | 0.8040 | 0.3801 | 0.6627 |
| FedPepTAO (pers., g16/l16) | 0.6108 | 0.8175 | 0.3596 | 0.5960 |
| **— Additive · Adapter —** | | | | |
| LLM-Adapters | 0.7782 | 0.7782 | 0.3734 | 0.6433 |
| FedDAT | 0.7975 | 0.7975 | 0.3725 | 0.6558 |
| **— Selective —** | | | | |
| BitFit | 0.7952 | 0.7952 | 0.3685 | 0.6530 |
| Surgical FT | 0.5924 | 0.5924 | 0.1840 | 0.4563 |
| FedSelect | 0.0000 | 0.6049 | 0.0000 | 0.2016 |

> † Extended to 200 rounds with early stopping; values come from the best checkpoints (Surgical FT R169, FedSelect R149).
> § FedSelect A_G/A_U remained ~0 after the R99 anomalous spike (0.141/0.166 → 0.000 at R109+); A_P continued improving to 0.605.

## Per-method aggregated results

(seed=0 single run; local budget varies by method—see the complete configuration tables below)

| Method | Params | A_G | A_P | A_U | O |
|---|---|---:|---:|---:|---:|
| **— Baselines —** | | | | | |
| Zero-shot LLaVA-Med | 0% | 0.0000 | 0.0000 | 0.0508 | 0.0169 |
| FedAvg + Full-FT | ~96%  | 0.7343 | 0.7343 | 0.2803 | 0.5830 |
| **— LoRA —** | | | | | |
| FedLoRA | 0.32% | 0.8033 | 0.8033 | 0.3614 | 0.6560 |
| FedSA-LoRA | 0.32% | 0.5556 | 0.8204 | 0.3619 | 0.5793 |
| FFA-LoRA | 0.29% | 0.6742 | 0.7949 | 0.3757 | 0.6149 |
| **—  Prompt —** | | | | | |
| PromptFL | <0.01% | 0.7549 | 0.7549 | 0.3761 | 0.6286 |
| FedPepTAO (no pers., all-32) | 0.02% | 0.8040 | 0.8040 | 0.3801 | 0.6627 |
| FedPepTAO (pers., g16/l16) | 0.02% | 0.6108 | 0.8175 | 0.3596 | 0.5960 |
| **— Adapter —** | | | | | |
| LLM-Adapters | 0.50% | 0.7782 | 0.7782 | 0.3734 | 0.6433 |
| FedDAT | 0.72% | 0.7975 | 0.7975 | 0.3725 | 0.6558 |
| **— Selective —** | | | | | |
| BitFit | 0.28% | 0.7952 | 0.7952 | 0.3685 | 0.6530 |
| FedSelect | ~24.5%  | 0.0000† | 0.6049† | 0.0000† | 0.2016† |
| Surgical FT | ~24.5% | 0.5924† | 0.5924† | 0.1840† | 0.4563† |

> **A_G** (global): the **global (server) model** evaluated on every non-generalization
> client's **test** split, averaged over the 6 clients.
> **A_P** (personalized): each client's **own local model** evaluated on its **own test**
> split, averaged over the 6 clients.
> **A_U** (generalization): the **global model** evaluated on the **entire VQA-RAD set**
> (the generalization client, unseen domain).
> **O** = mean(A_G, A_P, A_U).

---

## 完整实验参数与优化器

### 配置取值依据

旧结果的训练配置按以下优先级记录：

1. `VLM/*_result.txt`：完成实验时由程序写出的 `iters`、`wk_iters` 和方法专用参数；
2. `VLM/logs/*.out`：实际运行时打印的学习率、可训练参数量和评估轮次；
3. `slurm/job_vlm_*.sh`：batch size、学习率和方法专用启动参数；
4. `main_vlm.py`：未被启动命令覆盖的默认值。

修复后的数据路径、保存目录、完整验证和早停设置来自当前 `main_vlm.py`、`util/evalandprint_vlm.py` 与启动脚本，只适用于待重跑的 `./VLM_v2/`。旧表中现有 A_G/A_P/A_U/O 不据此改写。

### FedAvg-LoRA 参考架构重跑

FedAvg-LoRA 单独重跑到 `./VLM_v1/FedAvg-LoRA/`，不覆盖旧结果或其他 `VLM_v2` 方法。该配置冻结 CLIP vision encoder，完整训练并等权 FedAvg `mm_projector`，并在 Mistral 每层的 `q_proj/k_proj/v_proj/o_proj` 与 `gate_proj/up_proj/down_proj` 上训练和聚合 LoRA A/B（`r=8, alpha=16`）。训练采用 200 个通信轮、每轮 1 个完整 local epoch、每 5 轮评估、patience 8、至少完成 50 轮后才允许早停，并开启 resume；best/latest 权重、metrics CSV、loss CSV/PNG 和 result text 均写入该专用目录。

### 模型结构

| 项目 | 设置 |
|---|---|
| 基础模型 | LLaVA-Med v1.5，Mistral-7B |
| 实际模型路径 | `/data/zlh/models/llava-med-v1.5-mistral-7b`；CLIP：`/data/zlh/models/clip-vit-large-patch14-336` |
| 视觉编码器 | CLIP ViT-L/14-336，所有方法始终冻结 |
| 视觉连接器 | `mm_projector`（MLP projector，约 20.98M 参数） |
| 语言模型 | Mistral-7B，32 个 decoder layer，hidden size 4096，8 个 KV head，head dim 128 |
| 训练精度 | bf16；**模型权重没有 4-bit/8-bit 量化** |
| 分类形式 | 生成式 VQA，不使用分类头 |
| 对话模板 | Mistral instruct：`[INST] <image>\n{question} [/INST] {answer}</s>` |

只有 Full-FT、LoRA、Adapter、BitFit、Surgical FT、FedSelect 训练 connector；PromptFL 和 FedPepTAO 连 connector 也冻结。

### 公共训练与评估参数（修复后 `./VLM_v2/` 重跑协议）

| 参数 | 实际设置 | 说明/代码位置 |
|---|---:|---|
| 数据根目录 | `/data/zlh/datasets/` | 包含 SLAKE 与 VQA-RAD |
| 保存目录 | `./VLM_v2/` | 修复后重跑的 checkpoint、metrics、loss、result；旧结果保留在 `./VLM/` |
| device | CUDA | VLM 训练要求 GPU |
| GPU 数 | Zero-shot / Full-FT：1；其余：4 | 非 Full-FT 每张 GPU 一份模型 replica |
| 客户端并行 | `gpu_id = client_id % n_gpus` | 同 GPU 由锁串行，跨 GPU 并行 |
| dtype | bf16 | `--fp16` 名称具有误导性，代码实际映射到 bf16 |
| 客户端数 | 6 | SLAKE 按解剖位置 × 模态划分 |
| 客户端聚合权重 | 每个客户端 `1/6` | 等权，不按样本量加权；`alg/base_vlm.py:195-198` |
| DataLoader | train shuffle=True；val/test/unseen=False | `num_workers=0, pin_memory=False, drop_last=False` |
| 梯度累积 | 无（1） | 每个 mini-batch 执行一次 `optimizer.step()` |
| seed | 0 | PyTorch 与 NumPy |
| 通信轮数 | 200 | 除 Zero-shot 外所有训练方法统一为 200 个通信轮 |
| `eval_every` | 10 | 每 10 个通信轮评估一次 |
| `patience` | 3 | 连续 3 次评估未改善则停止 |
| `min_delta` | 0.001 | 验证均值至少提升 0.001 才算改善 |
| 验证范围 | 每客户端完整 validation | 同时计算全局 `G_val` 与个性化 `P_val`，以 `X_val=(G_val+P_val)/2` 早停 |
| `weight_decay` | 0.0 | 所有方法 |
| AdamW `betas/eps` | 未显式传入 | 使用库默认值；PyTorch AdamW 为 `(0.9,0.999)` / `1e-8` |
| 梯度裁剪 | max norm = 1.0 | `util/train_vlm.py:58-61`；FedSelect 同样为 1.0 |
| 训练目标 | teacher-forcing causal LM cross-entropy | 回答 token 的生成损失 |
| `max_new_tokens` | 32 | 评估生成长度 |
| 解码 | greedy，`do_sample=False` | 无采样、无 beam search |
| 指标 | normalized exact match | 小写、去标点、合并空白后完全匹配 |
| checkpoint | 最大 `X_val=(G_val+P_val)/2` | 保存 server/client 可训练状态、效率计数器和该轮 test 指标 |
| resume | 开启 | Zero-shot 除外；`VLM_v2` 与旧结果隔离 |

#### `wk_iters` 在 VLM 中的含义

`main_vlm.py:290-293`：

- `wk_iters=0`：每个通信轮，每个客户端完整遍历自己的训练集 **1 个 local epoch**；
- `wk_iters=N (N>0)`：每个通信轮，每个客户端只更新 **N 个 mini-batch step**，不是 N 个 epoch。

这与仓库中的 CLIP 训练入口语义不同。

### 一行一方法：完整参数总表

> 优化器、rounds、batch、本地预算和方法超参数沿用旧实验实际配置；“评估/早停”列改为 `./VLM_v2/` 的完整验证重跑协议。旧指标及最后一列的旧最佳索引仍来自 `./VLM/`，尚未由新协议复现。普通 AdamW 未显式传入 `betas/eps`，因此使用 PyTorch 默认 `(0.9,0.999)` / `1e-8`；AdamW8bit 的 `betas/eps` 未显式设置，使用 bitsandbytes 默认值。

| 方法 | `alg` / mode | 可训练参数（数量） | 优化器及全部传入参数 | rounds | batch | 每轮本地预算 | 评估/早停 | 方法专用超参数 | 公共训练与生成超参数 | 全局聚合 / 客户端私有 | 精度 / GC | 旧结果最佳索引* |
|---|---|---|---|---:|---:|---|---|---|---|---|---|---:|
| Zero-shot | `zeroshot_vlm` / `zeroshot` | 无（0%） | 无 | — | 4 | 无训练 | 单次完整评估；无早停 | 无 | `seed=0`; `max_new_tokens=32`; greedy; `do_sample=False`; `resume=False` | 无聚合 / 无私有参数 | bf16 / 关闭 | 0 |
| FedAvg + Full-FT | `fedavg_vlm` / `fullft` | connector + 全部 Mistral：decoder 0–31、embedding、final norm、lm_head（7262.71M，95.99%） | `bnb.optim.AdamW8bit`<br>`lr=2e-5, wd=0`<br>`betas/eps=库默认` | 100 | 2 | `wk=30`：30 mini-batches | `eval_every=10`; `patience=3`; `min_delta=0.001`; full val; `X=(G_val+P_val)/2` | 无方法额外超参 | `seed=0`; `grad_accum=1`; `clip_norm=1.0`; `max_new_tokens=32`; greedy; `do_sample=False`; `resume=True` | 全部等权 FedAvg / 无 | bf16 / 开启 | 89 |
| FedLoRA | `fedavglora_vlm` / `lora` | connector + 32层 Q/V 的 LoRA A+B（24.39M，0.32%） | `torch.optim.AdamW`<br>`lr=2e-4, betas=(0.9,0.999), eps=1e-8, wd=0` | 100 | 2 | `wk=0`：1 epoch | `eval_every=10`; `patience=3`; `min_delta=0.001`; full val; `X=(G_val+P_val)/2` | `r=8, alpha=16, scale=2, dropout=0`; targets=`q_proj,v_proj` | `seed=0`; `grad_accum=1`; `clip_norm=1.0`; `max_new_tokens=32`; greedy; `do_sample=False`; `resume=True` | connector+A+B FedAvg / 无 | bf16 / 开启 | 49 |
| FedSA-LoRA | `fedsalora_vlm` / `lora` | connector + 32层 Q/V 的 LoRA A+B（24.39M，0.32%） | `torch.optim.AdamW`<br>`lr=2e-4, betas=(0.9,0.999), eps=1e-8, wd=0` | 100 | 2 | `wk=0`：1 epoch | `eval_every=10`; `patience=3`; `min_delta=0.001`; full val; `X=(G_val+P_val)/2` | `r=8, alpha=16, scale=2, dropout=0`; targets=`q_proj,v_proj` | `seed=0`; `grad_accum=1`; `clip_norm=1.0`; `max_new_tokens=32`; greedy; `do_sample=False`; `resume=True` | connector+A FedAvg / B 私有；server 用平均 B | bf16 / 开启 | 39 |
| FFA-LoRA | `ffalora_vlm` / `ffalora` | connector + 32层 Q/V 的 LoRA B；A 冻结（22.29M，0.29%） | `torch.optim.AdamW`<br>`lr=2e-4, betas=(0.9,0.999), eps=1e-8, wd=0` | 100 | 2 | `wk=0`：1 epoch | `eval_every=10`; `patience=3`; `min_delta=0.001`; full val; `X=(G_val+P_val)/2` | `r=8, alpha=16, scale=2, dropout=0`; targets=`q_proj,v_proj` | `seed=0`; `grad_accum=1`; `clip_norm=1.0`; `max_new_tokens=32`; greedy; `do_sample=False`; `resume=True` | connector+B FedAvg / 无（但冻结 A 存在 replica 同步风险） | bf16 / 开启 | 19 |
| PromptFL | `promptfl_vlm` / `prompt` | 16×4096 soft prompt（65,536，<0.01%）；connector 也冻结 | `torch.optim.AdamW`<br>`lr=1e-3, betas=(0.9,0.999), eps=1e-8, wd=0` | 100 | 2 | `wk=0`：1 epoch | `eval_every=10`; `patience=3`; `min_delta=0.001`; full val; `X=(G_val+P_val)/2` | `n_prompt=16`; 初始化=token均值+`0.02·randn` | `seed=0`; `grad_accum=1`; `clip_norm=1.0`; `max_new_tokens=32`; greedy; `do_sample=False`; `resume=True` | prompt 全部 FedAvg / 无 | bf16 / 开启 | 69 |
| FedPepTAO（all-32） | `fedpeptao_vlm` / `fedpeptao` | 20×65536 prefix-KV embedding（1.31M，0.02%）；connector 也冻结 | `torch.optim.AdamW`<br>`lr=5e-3, betas=(0.9,0.999), eps=1e-8, wd=0` | 100 | 2 | `wk=0`：1 epoch | `eval_every=10`; `patience=3`; `min_delta=0.001`; full val; `X=(G_val+P_val)/2` | `n_prefix=20`; 32层×K/V×8 KV heads×128 dim; `prompt_layer_list=None` | `seed=0`; `grad_accum=1`; `clip_norm=1.0`; `max_new_tokens=32`; greedy; `do_sample=False`; `resume=True` | 32层 prefix 全部 FedAvg / 无 | bf16 / **关闭** | 99 |
| FedPepTAO（g16/l16） | `fedpeptao_vlm` / `fedpeptao` | 同上（1.31M，0.02%） | `torch.optim.AdamW`<br>`lr=5e-3, betas=(0.9,0.999), eps=1e-8, wd=0` | 100 | 2 | `wk=0`：1 epoch | `eval_every=10`; `patience=3`; `min_delta=0.001`; full val; `X=(G_val+P_val)/2` | `n_prefix=20`; `prompt_layer_list=0..15`; layer 16–31 私有 | `seed=0`; `grad_accum=1`; `clip_norm=1.0`; `max_new_tokens=32`; greedy; `do_sample=False`; `resume=True` | layer 0–15 prefix FedAvg / layer 16–31 prefix 私有 | bf16 / **关闭** | 29 |
| LLM-Adapters | `llmadapter_vlm` / `adapter` | connector + 每层 MLP 后的 adapter（37.89M，0.50%） | `torch.optim.AdamW`<br>`lr=2e-4, betas=(0.9,0.999), eps=1e-8, wd=0` | 100 | 2 | `wk=30`：30 mini-batches | `eval_every=10`; `patience=3`; `min_delta=0.001`; full val; `X=(G_val+P_val)/2` | `adapter_size=64`; 4096→64→4096; GELU; 32层 | `seed=0`; `grad_accum=1`; `clip_norm=1.0`; `max_new_tokens=32`; greedy; `do_sample=False`; `resume=True` | connector+adapter FedAvg / 无 | bf16 / 开启 | 39 |
| FedDAT | `feddat_vlm` / `feddat` | connector + 32层 `adapter_s` + `adapter_c`（54.80M，0.72%） | `torch.optim.AdamW`<br>`lr=1e-4, betas=(0.9,0.999), eps=1e-8, wd=0` | 100 | **1** | `wk=0`：1 epoch | `eval_every=10`; `patience=3`; `min_delta=0.001`; full val; `X=(G_val+P_val)/2` | `adapter_size=64, dat_alpha=0.5, dat_beta=0.5`; 双向 KL + CE | `seed=0`; `grad_accum=1`; `clip_norm=1.0`; `max_new_tokens=32`; greedy; `do_sample=False`; `resume=True` | connector+adapter_s FedAvg / adapter_c 私有 | bf16 / **关闭** | 29 |
| BitFit | `bitfit_vlm` / `bitfit` | 实际仅 connector（20.98M，0.28%）；Mistral 无 bias 可训 | `torch.optim.AdamW`<br>`lr=1e-4, betas=(0.9,0.999), eps=1e-8, wd=0` | 100 | 2 | `wk=0`：1 epoch | `eval_every=10`; `patience=3`; `min_delta=0.001`; full val; `X=(G_val+P_val)/2` | bias 名称筛选；但 Mistral Linear 为 `bias=False` | `seed=0`; `grad_accum=1`; `clip_norm=1.0`; `max_new_tokens=32`; greedy; `do_sample=False`; `resume=True` | connector FedAvg / 无 | bf16 / 开启 | 19 |
| Surgical FT | `surgicalft_vlm` / `surgical` | connector + decoder layer 0–7 全参数（约1.765B，约24.5%） | `bnb.optim.AdamW8bit`<br>`lr=2e-4, wd=0`<br>`betas/eps=库默认` | **200** | 2 | `wk=0`：1 epoch | `eval_every=10`; `patience=3`; `min_delta=0.001`; full val; `X=(G_val+P_val)/2` | `surgical_n_layers=8`; 从前往后选层 | `seed=0`; `grad_accum=1`; `clip_norm=1.0`; `max_new_tokens=32`; greedy; `do_sample=False`; `resume=True` | 全部可训练参数 FedAvg / 无 | bf16 / 开启 | 169 |
| FedSelect | `fedselect_vlm` / `fedselect` | 每轮 top-8 decoder layer + connector（有效约24.5%） | 每轮新建 `bnb.optim.AdamW8bit`<br>`lr=2e-4, wd=0`<br>`betas/eps=库默认`；无跨轮 optimizer state | **200** | 2 | `wk=0`：1 epoch，另加2个 probe batch | `eval_every=10`; `patience=3`; `min_delta=0.001`; full val; `X=(G_val+P_val)/2` | `fedselect_frac=0.25, fedselect_probe=2`; 按梯度 L2 norm 选 top-8/32 层 | `seed=0`; `grad_accum=1`; `clip_norm=1.0`; `max_new_tokens=32`; greedy; `do_sample=False`; `resume=True` | connector 全客户端 FedAvg；各层只聚合选择它的客户端 / 选中层保留本地状态 | bf16 / 开启 | 149 |

> **配置冲突说明**：`fedavg_vlm_r8_seed0_result.txt` 和 `llmadapter_vlm_a64_seed0_result.txt` 明确记录 `wk_iters=30`，但当前对应 SLURM 脚本已改为 `wk_iters=0`。本表对现有结果采用结果文件中的 30；这两个结果不能标记为“1 epoch/round”。
>
> **轮次编号说明**：上表保留的是旧 `./VLM/` 结果，其 `Best round` 为从 0 开始的 `a_iter`，所以 89/49/39 对应第 90/50/40 个通信轮。修复后的 `./VLM_v2/` 结果直接记录从 1 开始的实际通信轮数。

`alg/base_vlm.py:75-97` 中，普通方法给每个客户端保存独立 optimizer state，并在客户端切换 GPU 时从 CPU 恢复；FedSelect 是例外，每轮选择层后重新创建优化器。

### 各方法微调、聚合与私有参数

#### 1. Zero-shot LLaVA-Med

- **可训练参数**：0；CLIP、connector、Mistral 全部冻结；
- **聚合**：无；
- **优化器**：无；
- **参数量**：0 / 7566.22M（0%）。

#### 2. FedAvg + Full-FT

- **可训练**：完整 `mm_projector`、Mistral 32 个 decoder layer、`embed_tokens`、最终 RMSNorm、`lm_head`；
- **冻结**：CLIP vision tower；
- **聚合**：上述全部参数进行等权 FedAvg，并广播给所有客户端；
- **个性化参数**：无，因此 A_G 与 A_P 理论上相同；
- **参数量**：7262.71M / 7566.22M（95.99%）；
- **梯度检查点**：开启；
- **优化器**：AdamW8bit，lr=2e-5。

这里的“Full-FT”是 **connector + 完整 LLM**，不是整个 LLaVA-Med 全参，因为 CLIP vision tower 始终冻结。

#### 3. FedLoRA

- **LoRA 注入位置**：Mistral 32 层 self-attention 的 `q_proj` 和 `v_proj`；K/O projection 不加 LoRA；
- **LoRA 参数**：`r=8`、`alpha=16`、缩放系数 `alpha/r=2`，没有 LoRA dropout；
- **初始化**：A 使用 Kaiming uniform，B 初始化为 0；
- **可训练**：完整 connector + 所有 `lora_A` + `lora_B`；
- **聚合**：connector、A、B 全部 FedAvg；无私有参数；
- **参数量**：24.39M / 7569.63M（0.32%）；
- **优化器**：AdamW，lr=2e-4。

#### 4. FedSA-LoRA

- **模型和可训练参数**：与 FedLoRA 相同，即 connector + Q/V 上的 A、B；
- **全局聚合**：connector + `lora_A`；
- **客户端私有**：`lora_B` 不广播，每个客户端保留自己的 B；
- **服务器评估**：为形成 server model，服务器使用所有客户端 B 的平均值；
- **参数量**：24.39M / 7569.63M（0.32%）；
- **优化器**：AdamW，lr=2e-4。

#### 5. FFA-LoRA

- **LoRA 注入位置**：同样是 32 层的 `q_proj`、`v_proj`；
- **冻结**：随机初始化的 `lora_A`，它不进入 optimizer，也不进入聚合状态；
- **可训练并聚合**：`lora_B` + 完整 connector；
- **个性化参数**：设计上无；
- **参数量**：22.29M / 7569.63M（0.29%）；
- **优化器**：AdamW，lr=2e-4。

> **实现风险**：`alg/base_vlm.py:56-64` 的多 GPU 初始化同步只复制 `requires_grad=True` 的参数，冻结的 `lora_A` 不会被复制。因此代码注释虽声称所有 replica 共享相同 A，实际不同 GPU replica 可能保留不同的随机 A；这会偏离标准 FFA-LoRA 的共享固定 A 假设。

#### 6. PromptFL

- **冻结**：整个 LLaVA-Med，包括 CLIP、connector 和 Mistral；
- **可训练**：16 个 soft prompt embedding，每个维度为 4096，形状 `[16,4096]`；
- **初始化**：token embedding 均值 + `0.02 * randn`；
- **聚合**：全部 prompt embedding 做 FedAvg；无私有参数；
- **参数量**：65,536（约 0.07M，<0.01%）；
- **优化器**：AdamW，lr=1e-3。

#### 7. FedPepTAO

- **冻结**：CLIP、connector 和完整 Mistral；
- **可训练**：Prefix KV embedding，形状为 `[20, 32×2×8×128] = [20,65536]`；
- **参数量**：1,310,720（1.31M，约 0.02%）；
- **优化器**：AdamW，lr=5e-3；
- **梯度检查点**：关闭，因为会破坏 `past_key_values`。

两种运行方式：

| 变体 | 全局聚合 | 客户端私有 |
|---|---|---|
| no pers., all-32 | 32 层全部 prefix KV | 无 |
| pers., g16/l16 | decoder 0–15 层 prefix KV | decoder 16–31 层 prefix KV |

#### 8. LLM-Adapters

- **冻结**：CLIP 和原始 Mistral 权重；
- **可训练**：完整 connector，以及每个 Mistral layer 的 MLP 后串联 adapter；
- **adapter 结构**：`Linear(4096→64) → GELU → Linear(64→4096)`，32 层；
- **残差形式**：`MLP(x) + adapter(MLP(x))`；
- **初始化**：down weight `N(0,0.01)`；up weight/bias 为 0；
- **聚合**：connector + 全部 adapter 参数 FedAvg；无私有参数；
- **参数量**：37.89M / 7583.13M（0.50%）；
- **优化器**：AdamW，lr=2e-4。

#### 9. FedDAT

- **冻结**：CLIP、原始 Mistral 权重；
- **可训练**：connector + 每层全局 `adapter_s` + 每层私有 `adapter_c`；
- **adapter 结构**：每个都是 `Linear(4096→64) → GELU → Linear(64→4096)`；
- **冻结教师副本**：`adapter_s_hat`，每轮用最新 `adapter_s` 刷新；
- **损失**：
  - `L_s = CE(As) + 0.5·KL(As || DAT)`；
  - `L_DAT = CE(DAT) + 0.5·KL(DAT || As)`；
  - 总损失为两者之和；
- **全局聚合**：connector + `adapter_s`；
- **客户端私有**：`adapter_c`，从不通信；
- **服务器推理**：只使用 `adapter_s`；客户端推理使用 `adapter_s + adapter_c`；
- **参数量**：54.80M / 7616.95M（0.72%）；
- **优化器**：AdamW，lr=1e-4；
- **梯度检查点**：关闭，因为双 forward 的模式切换与重计算不兼容。

#### 10. BitFit

- **设计上可训练**：完整 connector + Mistral 中名称含 `bias` 的参数；
- **实际情况**：Mistral-7B Linear 使用 `bias=False`，RMSNorm 也没有 bias，因此 LLM 中实际没有可训练 bias；
- **有效可训练部分**：只有 connector；
- **聚合**：connector FedAvg；无私有参数；
- **参数量**：20.98M / 7566.22M（0.28%）；
- **优化器**：AdamW，lr=1e-4。

因此这里的 BitFit 实验实际上等价于 **connector-only tuning**，不是通常意义上的 LLM bias tuning。

#### 11. Surgical Fine-Tuning

- **可训练**：完整 connector + Mistral 前 8 个 decoder layer（layer 0–7）的全部参数；
- **冻结**：CLIP、decoder layer 8–31、embedding、最终 norm、lm_head；
- **聚合**：所有可训练参数 FedAvg；无私有参数；
- **参数量**：约 1.765B（约 24.5%）；
- **优化器**：AdamW8bit，lr=2e-4；
- **梯度检查点**：开启。

#### 12. FedSelect

- **梯度探测**：每客户端每轮先用 2 个 mini-batch，计算 32 个 decoder layer 的梯度 L2 norm；
- **层选择**：选择得分最高的 25%，即每轮每客户端 top-8 layer；
- **实际更新**：当轮选中的 8 层 + connector；其他层梯度置 0；
- **connector 聚合**：6 个客户端完整 FedAvg；
- **decoder layer 聚合**：每层只平均当轮选择该层的客户端；无人选择则保留上一轮 server 参数；
- **个性化**：客户端保存自己更新的 8 层；未选择层从 server 恢复；
- **有效更新量**：每轮约 24.5% 的 LLM + connector；
- **优化器**：每轮重新创建 AdamW8bit，lr=2e-4；
- **梯度裁剪**：1.0。

代码为了梯度排名把全部 32 层设为 `requires_grad=True`，但优化器只接收被选中的 8 层和 connector。因此“名义 requires_grad 参数量”和“实际更新参数量”不同。

### 梯度检查点设置

| 方法 | Gradient checkpointing |
|---|---|
| Zero-shot | 不使用 |
| FedLoRA / FedSA-LoRA / FFA-LoRA | 开启 |
| FedAvg Full-FT | 开启 |
| PromptFL | 开启 |
| LLM-Adapters | 开启 |
| BitFit | 开启 |
| Surgical FT | 开启 |
| FedSelect | 开启 |
| FedPepTAO | **关闭**（依赖 KV cache） |
| FedDAT | **关闭**（双 forward 模式切换） |

### 与早期 `run_vlm_benchmark.sh` 的差异

| 项目 | 早期统一脚本 | 当前结果实际配置 |
|---|---|---|
| 方法数 | 5 | 12 个算法、13 行结果（FedPepTAO 两个变体） |
| `wk_iters` | 统一 10 steps | 大多数 0=1 epoch；FedAvg/LLM-Adapters 结果记录 30 steps |
| `eval_every` | 5 | 10 |
| 早停 | 关闭 | `patience=3, min_delta=0.001` |
| 学习率 | 统一 2e-4 | 2e-5 至 5e-3，按方法不同 |
| 模型路径 | HuggingFace ID | 本地 `/share/public/qky/VLM/models/...` |
| 训练轮数 | 100 | Surgical FT / FedSelect 为 200 |

因此若复现实验，应优先使用 `slurm/job_vlm_*.sh`，同时注意 FedAvg 和 LLM-Adapters 的现有结果文件记录为 `wk_iters=30`，而当前脚本已改为 0。
