# Fed-Beach

Personalized Federated Learning benchmark for CLIP-based medical image classification, built on [PersonalizedFL](https://github.com/microsoft/PersonalizedFL) and extended for BiomedCLIP.

## Features

- Leave-one-out evaluation on **Fed-ISIC2019** and **Fed-GDR**
- Metrics: **A_G** (global), **A_P** (personalized), **A_U** (unseen), **Ō** (overall)
- BiomedCLIP backbone with frozen vision/text encoders
- Resume, early stopping, checkpoint saving, and loss-curve plotting

## Implemented Methods

| Category | Methods |
|----------|---------|
| Baselines | Zero-shot CLIP, FedAvg + Full-FT |
| Prompt | PromptFL, FedPGP, FedTPG |
| Adapter | FedCLIP, FedMedCLIP, FedMedCLIP-Full, FAA-CLIP |
| LoRA | FedLoRA, FedSA-LoRA, FFA-LoRA |
| Selective | Selective Layer FT, FedSelect, Surgical FT |

## Quick Start

```bash
# Leave-one-out experiment (single fold)
python main_leave_one_out.py \
    --dataset fed_isic2019 \
    --alg fedclip \
    --model biomedclip_fedclip \
    --unseen_client 0 \
    --iters 300 \
    --save_path ./CLIP/ISIC \
    --save_weights --plot_loss

# Run pending benchmark methods (multi-GPU)
bash run_pending.sh
```

## Results

See `results_isic.md` and `results_gdr.md` for per-fold and aggregated results.

## Project Structure

```
alg/           # Federated learning algorithms
network/       # Model definitions (BiomedCLIP variants)
datautil/      # Dataset loading and preprocessing
util/          # Training, evaluation, model selection
tools/         # Result aggregation scripts
CLIP/          # Experiment outputs (weights/logs excluded from git)
```

## Citation

If you use this codebase, please cite the original PersonalizedFL toolkit and the respective method papers.

## License

Based on Microsoft PersonalizedFL. See original repository for license details.
