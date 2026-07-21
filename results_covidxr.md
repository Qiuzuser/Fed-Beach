# Results Fed-COVID-XR (Label-Heterogeneous)

## Dataset Info

| Client | Source | Classes | Train | Val | Test |
|---:|---|---:|---:|---:|---:|
| 0 | QU | 3 (COVID-19, Non-COVID Pneumonia, Normal) | ~27k | ~3.4k | ~3.4k |
| 1 | Pakistani | 4 (COVID, Lung Opacity, Normal, Viral Pneumonia) | ~17k | ~2.1k | ~2.1k |
| 2 | GZ | 2 (Normal, Pneumonia) | ~5.2k | ~16 | ~624 |
| 3 | UMontreal | 3 (COVID-19, Other Pneumonia, Normal) | ~208 | ~26 | ~26 |
| 4 | RSNA | 3 (Normal, No Lung Opacity Not Normal, Lung Opacity) | ~21k | ~2.7k | ~2.7k |

- Model: BiomedCLIP (ViT-B/16 + PubMedBERT)
- Text template: "a photo of a {class_name}."
- Each client has its own text head (frozen); visual encoder shared via FedAvg
- Eval: every 10 rounds, patience=3, resume enabled
- Seed: 0

## Single-fold results

| Method | Unseen | A_G | A_P | A_U | O |
|---|---:|---:|---:|---:|---:|
| **— Baselines —** | | | | | |
| Zero-shot CLIP | 0 | — | — | — | — |
| Zero-shot CLIP | 1 | — | — | — | — |
| Zero-shot CLIP | 2 | — | — | — | — |
| Zero-shot CLIP | 3 | — | — | — | — |
| Zero-shot CLIP | 4 | — | — | — | — |
| FedAvg + Full-FT | 0 | — | — | — | — |
| FedAvg + Full-FT | 1 | — | — | — | — |
| FedAvg + Full-FT | 2 | — | — | — | — |
| FedAvg + Full-FT | 3 | — | — | — | — |
| FedAvg + Full-FT | 4 | — | — | — | — |
| **— Prompt —** | | | | | |
| PromptFL | 0 | — | — | — | — |
| PromptFL | 1 | — | — | — | — |
| PromptFL | 2 | — | — | — | — |
| PromptFL | 3 | — | — | — | — |
| PromptFL | 4 | — | — | — | — |
| FedPGP | 0 | — | — | — | — |
| FedPGP | 1 | — | — | — | — |
| FedPGP | 2 | — | — | — | — |
| FedPGP | 3 | — | — | — | — |
| FedPGP | 4 | — | — | — | — |
| FedTPG | 0 | — | — | — | — |
| FedTPG | 1 | — | — | — | — |
| FedTPG | 2 | — | — | — | — |
| FedTPG | 3 | — | — | — | — |
| FedTPG | 4 | — | — | — | — |
| **— Adapter —** | | | | | |
| FedCLIP | 0 | — | — | — | — |
| FedCLIP | 1 | — | — | — | — |
| FedCLIP | 2 | — | — | — | — |
| FedCLIP | 3 | — | — | — | — |
| FedCLIP | 4 | — | — | — | — |
| FACMIC | 0 | — | — | — | — |
| FACMIC | 1 | — | — | — | — |
| FACMIC | 2 | — | — | — | — |
| FACMIC | 3 | — | — | — | — |
| FACMIC | 4 | — | — | — | — |
| CLIP-Adapter | 0 | — | — | — | — |
| CLIP-Adapter | 1 | — | — | — | — |
| CLIP-Adapter | 2 | — | — | — | — |
| CLIP-Adapter | 3 | — | — | — | — |
| CLIP-Adapter | 4 | — | — | — | — |
| **— LoRA —** | | | | | |
| FedLoRA | 0 | — | — | — | — |
| FedLoRA | 1 | — | — | — | — |
| FedLoRA | 2 | — | — | — | — |
| FedLoRA | 3 | — | — | — | — |
| FedLoRA | 4 | — | — | — | — |
| FedSA-LoRA | 0 | — | — | — | — |
| FedSA-LoRA | 1 | — | — | — | — |
| FedSA-LoRA | 2 | — | — | — | — |
| FedSA-LoRA | 3 | — | — | — | — |
| FedSA-LoRA | 4 | — | — | — | — |
| FFA-LoRA | 0 | — | — | — | — |
| FFA-LoRA | 1 | — | — | — | — |
| FFA-LoRA | 2 | — | — | — | — |
| FFA-LoRA | 3 | — | — | — | — |
| FFA-LoRA | 4 | — | — | — | — |
| **— Selective —** | | | | | |
| Selective Layer FT | 0 | — | — | — | — |
| Selective Layer FT | 1 | — | — | — | — |
| Selective Layer FT | 2 | — | — | — | — |
| Selective Layer FT | 3 | — | — | — | — |
| Selective Layer FT | 4 | — | — | — | — |
| BitFit | 0 | — | — | — | — |
| BitFit | 1 | — | — | — | — |
| BitFit | 2 | — | — | — | — |
| BitFit | 3 | — | — | — | — |
| BitFit | 4 | — | — | — | — |
| FedAPT | 0 | — | — | — | — |
| FedAPT | 1 | — | — | — | — |
| FedAPT | 2 | — | — | — | — |
| FedAPT | 3 | — | — | — | — |
| FedAPT | 4 | — | — | — | — |
| OTP | 0 | — | — | — | — |
| OTP | 1 | — | — | — | — |
| OTP | 2 | — | — | — | — |
| OTP | 3 | — | — | — | — |
| OTP | 4 | — | — | — | — |

## Per-method aggregated results (mean ± std over 5 folds)

| Method | Params | #Folds | A_G | A_P | A_U | O |
|---|---|---:|---:|---:|---:|---:|
| **— Baselines —** | | | | | | |
| Zero-shot CLIP | 0% | —/5 | — | — | — | — |
| FedAvg + Full-FT | 100% | —/5 | — | — | — | — |
| **— Prompt —** | | | | | | |
| PromptFL | <0.01% | —/5 | — | — | — | — |
| FedPGP | <0.05% | —/5 | — | — | — | — |
| FedTPG | <0.05% | —/5 | — | — | — | — |
| **— Adapter —** | | | | | | |
| FedCLIP | ~0.4% | —/5 | — | — | — | — |
| FACMIC | ~0.5% | —/5 | — | — | — | — |
| CLIP-Adapter | ~0.3% | —/5 | — | — | — | — |
| **— LoRA —** | | | | | | |
| FedLoRA | 0.1%-1% | —/5 | — | — | — | — |
| FedSA-LoRA | 0.1%-1% | —/5 | — | — | — | — |
| FFA-LoRA | 0.05%-0.5% | —/5 | — | — | — | — |
| **— Selective —** | | | | | | |
| Selective Layer FT | 5%-20% | —/5 | — | — | — | — |
| BitFit | <0.1% | —/5 | — | — | — | — |
| FedAPT | <0.05% | —/5 | — | — | — | — |
| OTP | <0.05% | —/5 | — | — | — | — |
