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

| Method | A_G | A_P | A_U | O |
|---|---:|---:|---:|---:|
| **— Baselines —** | | | | |
| Zero-shot LLaVA-Med | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| FedAvg + Full-FT | 0.7343 | 0.7343 | 0.2803 | 0.5830 |
| **— LoRA —** | | | | |
| FedLoRA | 0.8151 | 0.8151 | 0.3988 | 0.6763 |
| FedSA-LoRA | 0.6490 | 0.7731 | 0.3797 | 0.6006 |
| FFA-LoRA | 0.8019 | 0.8019 | 0.3890 | 0.6643 |
| **— Additive · Prompt —** | | | | |
| PromptFL | - | - | - | - |
| FedPepTAO | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| **— Additive · Adapter —** | | | | |
| LLM-Adapters | 0.7782 | 0.7782 | 0.3734 | 0.6433 |
| FedDAT | - | - | - | - |
| **— Selective —** | | | | |
| BitFit | 0.7866 | 0.7866 | 0.3592 | 0.6441 |

## Per-method aggregated results

(seed=0 single run; FedAvg pending)

| Method | Params | A_G | A_P | A_U | O |
|---|---|---:|---:|---:|---:|
| **— Baselines —** | | | | | |
| Zero-shot LLaVA-Med | 0% | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| FedAvg + Full-FT | ~96% (connector+LLM) | - | - | - | - |
| **— LoRA —** | | | | | |
| FedLoRA | 0.32% | **0.8151** | **0.8151** | **0.3988** | **0.6763** |
| FedSA-LoRA | 0.32% | 0.6490 | 0.7731 | 0.3797 | 0.6006 |
| FFA-LoRA | 0.29% | 0.8019 | 0.8019 | 0.3890 | 0.6643 |
| **— Additive · Prompt —** | | | | | |
| PromptFL | <0.01% | - | - | - | - |
| FedPepTAO | ~0.02% | - | - | - | - |
| **— Additive · Adapter —** | | | | | |
| LLM-Adapters | ~0.53% | - | - | - | - |
| FedDAT | ~0.77% | - | - | - | - |
| **— Selective —** | | | | | |
| BitFit | ~0.27% | - | - | - | - |

> **A_G** (global): the **global (server) model** evaluated on every non-generalization
> client's **test** split, averaged over the 6 clients.
> **A_P** (personalized): each client's **own local model** evaluated on its **own test**
> split, averaged over the 6 clients.
> **A_U** (generalization): the **global model** evaluated on the **entire VQA-RAD set**
> (the generalization client, unseen domain).
> **O** = mean(A_G, A_P, A_U).
