# FedISIC Benchmark Results (5-fold LOO)

| Method | Params (%) | FedISIC_A_G (%) | FedISIC_A_P (%) | FedISIC_A_U (%) | FedISIC_Ō (%) |
|--------|------------|---------|---------|---------|---------|
| **Baselines** | | | | | |
| Zero-shot CLIP | 0% | 25.10 | 25.10 | 25.10 | 25.10 |
| FedAvg + Full-FT | 100% | 57.23 | 57.23 | 53.85 | 56.11 |
| **Prompt** | | | | | |
| PromptFL | <0.01% | N/A | N/A | N/A | N/A |
| FedOTP | <0.05% | N/A | N/A | N/A | N/A |
| FedAPT | <0.05% | N/A | N/A | N/A | N/A |
| **Adapter** | | | | | |
| FedCLIP | ~0.4% | N/A | N/A | N/A | N/A |
| FACMIC | ~0.5% | N/A | N/A | N/A | N/A |
| CLIP-Adapter | ~0.3% | N/A | N/A | N/A | N/A |
| **LoRA** | | | | | |
| FedAvg-LoRA | 0.1%-1% | N/A | N/A | N/A | N/A |
| FedSA-LoRA | 0.1%-1% | N/A | N/A | N/A | N/A |
| FFA-LoRA | 0.05%-0.5% | N/A | N/A | N/A | N/A |
| **Selective** | | | | | |
| LP++ | <0.01% | N/A | N/A | N/A | N/A |
| BitFit (CLIP) | ~0.1% | N/A | N/A | N/A | N/A |
| Last-K Block FT | 5%-20% | N/A | N/A | N/A | N/A |
