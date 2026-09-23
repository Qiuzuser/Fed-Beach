# Fed-Beach

Personalized Federated Learning benchmark for CLIP-based medical image classification, built on [PersonalizedFL](https://github.com/microsoft/PersonalizedFL) and extended for BiomedCLIP.

## Features

- Leave-one-out evaluation on **Fed-ISIC2019**, **Fed-GDR**, **Camelyon17**, and **Fed-COVID-XR**
- VLM evaluation on SLAKE (six clients), with VQA-RAD as the unseen domain
- Metrics: **A_G** (global), **A_P** (personalized), **A_U** (unseen), **Ō** (overall)
- Non-quantized BiomedCLIP and LLaVA-Med with BF16 fine-tuning
- Resume, early stopping, checkpoint saving, and loss-curve plotting

## Implemented Methods

| Category | Methods |
|----------|---------|
| Baselines | Zero-shot CLIP, FedAvg + Full-FT |
| Prompt | PromptFL, FedPGP, FedTPG |
| Adapter | FedCLIP, FedMedCLIP (masked FAM + private MLP), FAA-CLIP |
| LoRA | FedLoRA, FedSA-LoRA, FFA-LoRA |
| Selective | Selective Layer FT, FedSelect, Surgical FT |

## Quick Start

The current experiment contract is documented in [BENCHMARK_PROTOCOL.md](BENCHMARK_PROTOCOL.md).
New runs use `CLIP_v3/` and `VLM_v3/`; historical results keep their original protocol.

There are exactly five experiment launchers:

| Experiment | Launcher | Folds |
|---|---|---|
| Fed-ISIC2019 | `run_isic_benchmark.sh` | 6 |
| Fed-GDR | `run_gdr_benchmark.sh` | 6 |
| Camelyon17 | `run_camelyon17_benchmark.sh` | 5 |
| Fed-COVID-XR | `run_covidxr_benchmark.sh` | 5 |
| SLAKE → VQA-RAD | `run_vlm_benchmark.sh` | Fixed unseen dataset |

```bash
# CLIP: GPU IDs, method selection, unseen client (all are optional)
bash run_isic_benchmark.sh 0,1 all all
bash run_gdr_benchmark.sh 0 fedavglora all
bash run_camelyon17_benchmark.sh 1 fedselect 2
bash run_covidxr_benchmark.sh 0,1 all all

# VLM: GPU IDs, method selection
bash run_vlm_benchmark.sh 0 all
bash run_vlm_benchmark.sh 0,1,2,3 fedavglora_vlm

# List method names and configuration variables without launching training
bash run_isic_benchmark.sh --help
bash run_vlm_benchmark.sh --help
```

CLIP `all` runs the 14 main-table methods (two baselines plus three methods in each
of four families). `extended` also runs FedOTP, FedAPT, CLIP-Adapter, FACMIC, LP++,
BitFit, `fedmedclip_fam_only` (FedMedCLIP ablation), `tripclip` (TRIP-CLIP), `fedpego` (FedAvg + PEGO-CLIP), `clipast` (FedAvg + CLIP-AST†), and `fedavglora_r16`
(the rank-16 parameter-budget comparison); each can also be selected by name.
`fedmedclip_full` remains a compatibility alias for the complete main method;
old simplified/full checkpoints cannot resume under the corrected recipe.
See [FedMedCLIP reproduction choices](docs/CLIP_FedMedCLIP.md), [PEGO settings and adaptation](docs/CLIP_FedAvg_PEGO.md) and
[TRIP settings and adaptation](docs/CLIP_TRIP.md).
[CLIP-AST settings and adaptation](docs/CLIP_FedAvg_AST.md) preserves selection in
both encoders, adds an explicitly accounted search phase, and uses sample-weighted
FedAvg on the shared selected parameters. Run `bash run_isic_benchmark.sh 0 clipast all`
(or another CLIP dataset launcher). VLM `all` runs its
12 currently implemented methods. Rerun the same command to resume compatible
checkpoints; separate resume scripts are unnecessary.

Selective Layer FT now implements the paper's dynamic client-specific block
selection (`lastkblocks` is only the legacy CLI identifier). Only original visual
Transformer block parameters can update; the text classifier and everything
outside those blocks stay frozen. SGD, selection defaults, official-code fixes,
probe costs and the required fresh output directory for historical runs are
documented in [Selective Layer FT reproduction](docs/CLIP_Selective_Layer_FT.md).

FedSelect now partitions original visual block parameters into shared/private
coordinates, with official SGD lr=0.05 and full private/shared LocalAlt passes.
Its one cycle per round makes **two data passes**, explicitly recorded as a
budget exception. See [FedSelect reproduction](docs/CLIP_FedSelect.md) for
mask semantics, server G/U construction and incompatible historical Adapter runs.

CLIP uses one serial task queue per GPU, distributing method/fold pairs across
GPUs. VLM runs methods sequentially, using the listed GPUs for each method's
clients. An omitted GPU argument uses `CUDA_VISIBLE_DEVICES`, or GPU 0 if unset.

Activate the appropriate Python environment first, or set `CLIP_PYTHON` /
`VLM_PYTHON` to an interpreter path. CLIP defaults to `/data/zlh/databases/`;
set `CLIP_DATA_ROOT` to the parent of `fed-isic2019/`, `FedGDR/`,
`camelyon17_v1.0/`, or `FL-COVID-XR/` as appropriate. VLM paths use `VLM_DATA_ROOT`
and `VLM_MODEL`. Output roots and seeds are configurable via `CLIP_SAVE_DIR`,
`CLIP_SEED`, `VLM_SAVE_DIR`, and `VLM_SEED`.

All launchers use 200 maximum rounds, one local epoch by default (CLIP FedSelect
uses the two-pass LocalAlt exception above), evaluation every five
rounds, patience eight, and at least 50 training rounds. Batch size is 32 for CLIP
and 16 for VLM. Method-specific optimizer settings remain in the algorithms and
learning rates/structural settings in each launcher. Zero-shot only evaluates.
Slurm can submit these same scripts directly with cluster-specific `sbatch`
resource options; there are no additional job wrappers. The environment setup
utility is at `tools/setup_vlm_env.sh`; the optional GPU diagnostic is at
`tests/test_parallel_gpu.sh`. Historical upload scripts are archived.

## Results

CLIP logs and per-fold outputs are under `CLIP_v3/{ISIC,GDR,Camelyon17,COVIDXR}/`.
Each launcher refreshes `results.md` and `results.html` in its output directory
after its selected tasks finish successfully. VLM outputs are under `VLM_v3/`.
Historical root-level `results_*.md` / `results_*.html` reports are preserved in
`archive/reports/`. Raw experiment directories and checkpoints remain in place.

```bash
# Read-only progress and scores, or refresh periodically
python tools/aggregate_results.py --save_dir CLIP_v3/ISIC --folds 6 --print
python tools/aggregate_results.py --save_dir CLIP_v3/ISIC --folds 6 --watch --interval 10

# Write reports inside the selected dataset output directory
python tools/aggregate_results.py --save_dir CLIP_v3/ISIC --folds 6 --include_extra
```

The result tool distinguishes final result files from CSV-only observations;
CSV existence does not prove that a process is running. See the current
[usage guide](docs/USAGE_GUIDE.md) and [leave-one-domain-out guide](docs/LEAVE_ONE_OUT_README.md).

## Tests and archive

```bash
python -m unittest discover -s tests -t . -q
# Alternatively, when pytest is installed:
python -m pytest
```

Current CPU regression tests are in `tests/`. They exercise small fixtures and
mock launcher commands without downloading models or running real experiments.
The CPU VLM fixtures substitute GPU-only dependencies; GPU optimizer execution
is outside these tests. Default discovery excludes archived scripts.

[archive/README.md](archive/README.md) records the migration and replacements.
Archived files retain their original bytes; `archive/manifest.json` records
source paths, archive paths and SHA-256 checksums. They are historical records,
not supported experiment entry points.

## Project Structure

```
alg/           # Federated learning algorithms
network/       # Model definitions (BiomedCLIP variants)
datautil/      # Dataset loading and preprocessing
util/          # Training, evaluation, model selection
tools/         # Result aggregation, monitoring, plotting, environment setup
tests/         # Current regression tests and optional GPU diagnostic
docs/          # Current guides and annotated parameter reference
archive/       # Legacy tools, original reference code, historical reports
CLIP/          # Experiment outputs (weights/logs excluded from git)
CLIP_v3/       # Current CLIP protocol outputs
VLM_v3/        # Current VLM protocol outputs
```

## Citation

If you use this codebase, please cite the original PersonalizedFL toolkit and the respective method papers.

## License

Based on Microsoft PersonalizedFL. See original repository for license details.
