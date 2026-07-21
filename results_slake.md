# Fed-SLAKE VLM Benchmark Results

**Model**: LLaVA-Med 1.5 (Mistral-7B). Trainable = **visual connector (MLP projector) + LLM**
(LoRA or full); the **CLIP vision encoder is always frozen**.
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

## Single-run results

> **Local training**: 1 epoch per communication round (wk_iters=0).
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

> † Run still in progress (extended to 200 rounds with early-stop; Surgical FT at R190+, FedSelect at R170+); values from latest best checkpoint (Surgical FT R169, FedSelect R149).
> § FedSelect A_G/A_U remain ~0 since the R99 anomalous spike (0.141/0.166 → 0.000 at R109+), confirming that jump was noise. A_P continues to improve monotonically (0.526 → 0.605).

## Per-method aggregated results

(seed=0 single run; 1 epoch/round)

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
| FedPepTAO | ~0.02% | 0.6108 | 0.8175 | 0.3596 | 0.5960 |
| **— Adapter —** | | | | | |
| LLM-Adapters | ~0.53% | 0.7782 | 0.7782 | 0.3734 | 0.6433 |
| FedDAT | ~0.77% | 0.7975 | 0.7975 | 0.3725 | 0.6558 |
| **— Selective —** | | | | | |
| BitFit | ~0.27% | 0.7952 | 0.7952 | 0.3685 | 0.6530 |
| FedSelect | ~24.5%  | 0.0000† | 0.6049† | 0.0000† | 0.2016† |
| Surgical FT | ~24.5% | 0.5924† | 0.5924† | 0.1840† | 0.4563† |

> **A_G** (global): the **global (server) model** evaluated on every non-generalization
> client's **test** split, averaged over the 6 clients.
> **A_P** (personalized): each client's **own local model** evaluated on its **own test**
> split, averaged over the 6 clients.
> **A_U** (generalization): the **global model** evaluated on the **entire VQA-RAD set**
> (the generalization client, unseen domain).
> **O** = mean(A_G, A_P, A_U).
