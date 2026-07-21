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
| Zero-shot CLIP | 0 | 0.0734 | 0.0734 | 0.1002 | 0.0824 |
| Zero-shot CLIP | 1 | 0.0746 | 0.0746 | 0.1212 | 0.0901 |
| Zero-shot CLIP | 2 | 0.0921 | 0.0921 | 0.0571 | 0.0804 |
| Zero-shot CLIP | 3 | 0.0828 | 0.0828 | 0.0564 | 0.0740 |
| Zero-shot CLIP | 4 | 0.0916 | 0.0916 | 0.0422 | 0.0751 |
| FedAvg + Full-FT | 0 | 0.8118 | 0.8380 | 0.9199 | 0.8566 |
| FedAvg + Full-FT | 1 | 0.8311 | 0.8249 | 0.7541 | 0.8034 |
| FedAvg + Full-FT | 2 | — | — | — | — |
| FedAvg + Full-FT | 3 | — | — | — | — |
| FedAvg + Full-FT | 4 | — | — | — | — |
| **— Prompt —** | | | | | |
| PromptFL | 0 | 0.5208 | 0.5208 | 0.4800 | 0.5072 |
| PromptFL | 1 | 0.6103 | 0.6103 | 0.3897 | 0.5368 |
| PromptFL | 2 | 0.5789 | 0.5789 | 0.2518 | 0.4699 |
| PromptFL | 3 | 0.5819 | 0.5819 | 0.3502 | 0.5046 |
| PromptFL | 4 | 0.6737 | 0.6737 | 0.2675 | 0.5383 |
| FedPGP | 0 | 0.0005 | 0.7692 | 0.0000 | 0.2566 |
| FedPGP | 1 | — | — | — | — |
| FedPGP | 2 | — | — | — | — |
| FedPGP | 3 | — | — | — | — |
| FedPGP | 4 | — | — | — | — |
| FedTPG | 0 | 0.5481 | 0.5481 | 0.4938 | 0.5300 |
| FedTPG | 1 | 0.6025 | 0.6025 | 0.4016 | 0.5355 |
| FedTPG | 2 | 0.5960 | 0.5960 | 0.3256 | 0.5059 |
| FedTPG | 3 | — | — | — | — |
| FedTPG | 4 | — | — | — | — |
| **— Adapter —** | | | | | |
| FedCLIP | 0 | 0.6167 | 0.6038 | 0.4793 | 0.5666 |
| FedCLIP | 1 | 0.5780 | 0.6274 | 0.3544 | 0.5199 |
| FedCLIP | 2 | 0.6120 | 0.6467 | 0.9205 | 0.7264 |
| FedCLIP | 3 | 0.6121 | 0.6807 | 0.6579 | 0.6502 |
| FedCLIP | 4 | 0.6312 | 0.6961 | 0.4472 | 0.5915 |
| FACMIC | 0 | 0.5602 | 0.5631 | 0.6420 | 0.5885 |
| FACMIC | 1 | 0.6857 | 0.6691 | 0.4324 | 0.5957 |
| FACMIC | 2 | 0.5242 | 0.5555 | 0.6863 | 0.5887 |
| FACMIC | 3 | 0.6200 | 0.6211 | 0.6385 | 0.6265 |
| FACMIC | 4 | 0.6789 | 0.6910 | 0.4582 | 0.6094 |
| CLIP-Adapter | 0 | 0.5932 | 0.6367 | 0.6467 | 0.6255 |
| CLIP-Adapter | 1 | 0.6719 | 0.6825 | 0.5761 | 0.6435 |
| CLIP-Adapter | 2 | 0.5997 | 0.6530 | 0.9089 | 0.7205 |
| CLIP-Adapter | 3 | 0.6933 | 0.7854 | 0.4703 | 0.6497 |
| CLIP-Adapter | 4 | 0.7844 | 0.7735 | 0.4310 | 0.6630 |
| **— LoRA —** | | | | | |
| FedLoRA | 0 | 0.5755 | 0.6561 | 0.5452 | 0.5923 |
| FedLoRA | 1 | 0.6434 | 0.6421 | 0.5186 | 0.6014 |
| FedLoRA | 2 | 0.5694 | 0.6145 | 0.6587 | 0.6142 |
| FedLoRA | 3 | — | — | — | — |
| FedLoRA | 4 | — | — | — | — |
| FedSA-LoRA | 0 | — | — | — | — |
| FedSA-LoRA | 1 | — | — | — | — |
| FedSA-LoRA | 2 | — | — | — | — |
| FedSA-LoRA | 3 | — | — | — | — |
| FedSA-LoRA | 4 | — | — | — | — |
| FFA-LoRA | 0 | 0.5858 | 0.6151 | 0.5764 | 0.5924 |
| FFA-LoRA | 1 | 0.6501 | 0.6736 | 0.5302 | 0.6180 |
| FFA-LoRA | 2 | 0.5115 | 0.5037 | 0.8111 | 0.6088 |
| FFA-LoRA | 3 | 0.6474 | 0.6758 | 0.5487 | 0.6240 |
| FFA-LoRA | 4 | — | — | — | — |
| **— Selective —** | | | | | |
| Selective Layer FT | 0 | 0.7788 | 0.7974 | 0.9566 | 0.8442 |
| Selective Layer FT | 1 | 0.8155 | 0.8077 | 0.9110 | 0.8447 |
| Selective Layer FT | 2 | 0.8180 | 0.8292 | 0.9932 | 0.8801 |
| Selective Layer FT | 3 | — | — | — | — |
| Selective Layer FT | 4 | — | — | — | — |
| BitFit | 0 | 0.6018 | 0.6691 | 0.6151 | 0.6287 |
| BitFit | 1 | 0.7067 | 0.7361 | 0.7387 | 0.7272 |
| BitFit | 2 | — | — | — | — |
| BitFit | 3 | — | — | — | — |
| BitFit | 4 | — | — | — | — |
| FedAPT | 0 | 0.5141 | 0.7506 | 0.7372 | 0.6673 |
| FedAPT | 1 | 0.5730 | 0.7733 | 0.6177 | 0.6547 |
| FedAPT | 2 | — | — | — | — |
| FedAPT | 3 | — | — | — | — |
| FedAPT | 4 | — | — | — | — |
| FedOTP | 0 | — | — | — | — |
| FedOTP | 1 | — | — | — | — |
| FedOTP | 2 | — | — | — | — |
| FedOTP | 3 | — | — | — | — |
| FedOTP | 4 | — | — | — | — |

## Per-method aggregated results (mean ± std over completed folds)

| Method | Params | #Folds | A_G | A_P | A_U | O |
|---|---|---:|---:|---:|---:|---:|
| **— Baselines —** | | | | | | |
| Zero-shot CLIP | 0% | 5/5 | 0.0829±0.0080 | 0.0829±0.0080 | 0.0754±0.0300 | 0.0804±0.0058 |
| FedAvg + Full-FT | 100% | 2/5 | 0.8215±0.0096 | 0.8315±0.0066 | 0.8370±0.0829 | 0.8300±0.0266 |
| **— Prompt —** | | | | | | |
| PromptFL | <0.01% | 5/5 | 0.5931±0.0497 | 0.5931±0.0497 | 0.3478±0.0835 | 0.5114±0.0251 |
| FedPGP | <0.05% | 1/5 | 0.0005 | 0.7692 | 0.0000 | 0.2566 |
| FedTPG | <0.05% | 3/5 | 0.5822±0.0243 | 0.5822±0.0243 | 0.4070±0.0688 | 0.5238±0.0129 |
| **— Adapter —** | | | | | | |
| FedCLIP | ~0.4% | 5/5 | 0.6100±0.0175 | 0.6509±0.0338 | 0.5719±0.2002 | 0.6109±0.0714 |
| FACMIC | ~0.5% | 5/5 | 0.6138±0.0638 | 0.6200±0.0545 | 0.5715±0.1047 | 0.6018±0.0145 |
| CLIP-Adapter | ~0.3% | 5/5 | 0.6685±0.0699 | 0.7062±0.0617 | 0.6066±0.1693 | 0.6604±0.0324 |
| **— LoRA —** | | | | | | |
| FedLoRA | 0.1%-1% | 3/5 | 0.5961±0.0335 | 0.6376±0.0173 | 0.5742±0.0608 | 0.6026±0.0090 |
| FedSA-LoRA | 0.1%-1% | 0/5 | — | — | — | — |
| FFA-LoRA | 0.05%-0.5% | 4/5 | 0.5987±0.0565 | 0.6170±0.0698 | 0.6166±0.1135 | 0.6108±0.0119 |
| **— Selective —** | | | | | | |
| Selective Layer FT | 5%-20% | 3/5 | 0.8041±0.0179 | 0.8114±0.0132 | 0.9536±0.0336 | 0.8563±0.0168 |
| BitFit | <0.1% | 2/5 | 0.6542±0.0524 | 0.7026±0.0335 | 0.6769±0.0618 | 0.6780±0.0492 |
| FedAPT | <0.05% | 2/5 | 0.5435±0.0294 | 0.7620±0.0113 | 0.6774±0.0597 | 0.6610±0.0063 |
| FedOTP | <0.05% | 0/5 | — | — | — | — |

## Current run status (job 81933–81947, 2026-07-06 22:55)

- 10 jobs RUNNING (2 GPUs each), 5 PENDING
- Nodes: g03/g04 (a100), g05/g06 (3090), g07 (a800), g08 (h100)
- QOS limits: `cpu=2, gres/gpu=2, mem=32G, --time=02:00:00` per job
- Prior 24h/4-GPU jobs (81678–81684) were cancelled at 22:31 by admin/QOS
- 30 folds pending; with `--resume` all continue from their last checkpoint
