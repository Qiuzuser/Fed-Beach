# Fed-Beach

Personalized Federated Learning benchmark for CLIP-based medical image classification, built on [PersonalizedFL](https://github.com/microsoft/PersonalizedFL) and extended for BiomedCLIP.

## Features

- Leave-one-out evaluation on **Fed-ISIC2019**, **Fed-GDR**, **Camelyon17**, and **Fed-COVID-XR**
- VLM evaluation on SLAKE (six clients), with VQA-RAD as the unseen domain
- Metrics: **A_G** (global), **A_P** (personalized), **A_U** (unseen), **Ō** (overall)
- Non-quantized BiomedCLIP and LLaVA-Med with BF16 fine-tuning
- Resume, early stopping, checkpoint saving, and loss-curve plotting

## Implemented Methods

The CLIP benchmark retains **13 methods**: FedAvg full fine-tuning as the
baseline, plus the following four families.

| Fine-tuning family | Global | P | U |
|---|---|---|---|
| LoRA | FedLoRA | FedSA-LoRA | FedAvg + PEGO-CLIP† |
| Prompt | PromptFL | FedPGP | TRIP-CLIP |
| Adapter | FedCLIP | FedMedCLIP | FedAvg + CLIP-Adapter† |
| Selective | Selective Layer FT | FedSelect | FedAvg + CLIP-AST† |

PEGO is the published spelling of the method called FEGO in the experiment plan.
† denotes a federated adaptation. Column labels specify benchmark grouping;
every method is evaluated on G/P/U/O, and a U label does not imply that the
original paper proposed a federated domain-generalization method.
CLI names and model mappings are in [the method roster](docs/CLIP_METHODS.md).

The VLM benchmark also retains **13 methods**: FedAvg full fine-tuning
(`fedavg_vlm`) plus the following twelve methods.

| Fine-tuning family | Global | P | U |
|---|---|---|---|
| LoRA | FedAvg + LoRA | FedSA-LoRA-LLaVA† | FedAvg + PEGO-LLaVA† |
| Prompt | PromptFL-LLaVA | FedPGP-LLaVA† | TRIP-LLaVA† |
| Adapter | FedDAT-LLaVA† | C2A-LLaVA | FedSDAF-LLaVA† |
| Selective | Selective Layer FT-LLaVA† | SubFLOT‡-LLaVA† | FedAvg + SPIDER‡ |

CLI names, reproduction notes and cleanup compatibility are in
[the VLM method roster](docs/VLM_METHODS.md).
Current H20 runs and FedSA comparisons use `VLM_new/`; see
[VLM experiment artifacts](docs/VLM_ARTIFACTS.md) for result locations and retention rules.

## Quick Start

The current experiment contract is documented in [BENCHMARK_PROTOCOL.md](BENCHMARK_PROTOCOL.md).
New runs use `CLIP_v3/` and `VLM_v3/`; historical results keep their original protocol.

There are exactly five experiment launchers:

| Experiment | Launcher | Folds |
|---|---|---|
| Fed-ISIC2019 | `run_isic_benchmark.sh` | 6 |
| Fed-GDR | `run_gdr_benchmark.sh` | 6 |
| Camelyon17 | `run_camelyon17_benchmark.sh` | 5 |
| Fed-COVID-XR (QU / GZ / UMontreal / RSNA) | `run_covidxr_benchmark.sh` | 4 |
| SLAKE → VQA-RAD | `run_vlm_benchmark.sh` | Fixed unseen dataset |

```bash
# CLIP: GPU IDs, method selection, unseen client (all are optional)
bash run_isic_benchmark.sh 0,1 all all
bash run_gdr_benchmark.sh 0 fedavglora all
bash run_camelyon17_benchmark.sh 1 fedselect 2
bash run_covidxr_benchmark.sh 0,1 all all

# COVID-XR requires the audited fixed split; see docs/COVIDXR_SPLIT.md.

# VLM: GPU IDs, method selection
bash run_vlm_benchmark.sh 0 all
bash run_vlm_benchmark.sh 0,1,2,3 fedavglora_vlm

# List method names and configuration variables without launching training
bash run_isic_benchmark.sh --help
bash run_vlm_benchmark.sh --help
```

CLIP `all` runs exactly these 13 methods; each can also be selected by its CLI
name. The former `extended` selection and retired method aliases are no longer
accepted. `fedmedclip` is the complete masked FAM + private MLP implementation;
historical simplified/full checkpoints cannot resume under the corrected recipe.
See [FedMedCLIP reproduction choices](docs/CLIP_FedMedCLIP.md), [PEGO settings and adaptation](docs/CLIP_FedAvg_PEGO.md) and
[TRIP settings and adaptation](docs/CLIP_TRIP.md).
[CLIP-AST settings and adaptation](docs/CLIP_FedAvg_AST.md) preserves selection in
both encoders, adds an explicitly accounted search phase, and uses sample-weighted
FedAvg on the shared selected parameters. Run `bash run_isic_benchmark.sh 0 clipast all`
(or another CLIP dataset launcher). VLM `all` runs its
13 selected methods. Rerun the same command to resume compatible
checkpoints; separate resume scripts are unnecessary.

COVID-XR uses one fixed, audited four-source manifest for all methods and training
seeds. Raw images are unchanged; CT, ambiguous labels and matched QU copies
are excluded by manifest, preserving original-source patient groups. Missing
classes or unresolved QU patient identities block strict
patient-isolated training. See [the data audit protocol](docs/COVIDXR_SPLIT.md).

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

VLM full FedAvg trains the CLIP vision encoder, projector, and complete Mistral
LLM, using the CoVFT full-FT baseline's AdamW recipe and sample-weighted FedAvg.
Historical frozen-vision checkpoints are incompatible; see [VLM FedAvg](docs/VLM_FedAvg.md).

VLM FedAvg+LoRA freezes CLIP, trains LoRA on all Mistral Q/K/V/O and
gate/up/down projections, and fully trains the projector. It transfers the
requested CLIP-LoRA recipe (alpha=1, dropout=0.25, AdamW with cosine
decay), with rank=16 as requested for the PEGO parameter-budget comparison,
to VQA, with sample-weighted A/B aggregation and independent resumable
client optimizer states. See [VLM FedAvg+LoRA](docs/VLM_FedAvg_LoRA.md)
for the source, adaptation choices, and checkpoint compatibility.

FedSA-LoRA-LLaVA† uses the same seven projection locations with the official
FedSA LLM recipe: SGD lr=0.005, r=8, alpha=16, dropout=0.05. A and the full
projector are sample-weighted; B stays private during training. Evaluation
uploads and arithmetically averages visible clients' B for G/U, without
overwriting private B. See [VLM FedSA-LoRA](docs/VLM_FedSA_LoRA.md).

FedAvg + PEGO-LLaVA† (`fedpego_vlm`) freezes CLIP and the original Mistral
weights, adding four rank-four groups to all seven Mistral projections and
fully training the projector. It extends the official Preserve/Diversify
penalties to all seven locations and averages each group's A/B separately,
plus the projector. The source recipe uses Adam lr=5e-4, lambda=1e-3,
unit scaling, no LoRA dropout and no scheduler. Exact tiled regularization
limits intermediate memory; the full 7B training cost has not been measured.
See [VLM PEGO settings, adaptation and tests](docs/VLM_FedAvg_PEGO.md).

PromptFL-LLaVA† (`promptfl_vlm`) freezes CLIP, the projector and all original
Mistral parameters, training only 16 input soft tokens. It uses the official
PromptFL SGD recipe (lr=1e-3, momentum=0.9, wd=5e-4), one constant warmup
epoch at 1e-5, epoch-wise cosine decay and equal client averaging. The BF16
backbone receives a BF16 view of FP32 master prompts; client momentum,
schedulers and RNG state resume independently. Historical AdamW checkpoints
are incompatible. See [VLM PromptFL reproduction](docs/VLM_PromptFL.md).

FedPGP-LLaVA† (`fedpgp_vlm`) also freezes the projector and both original
encoders. Its input prompt follows the image tokens: a shared 16-token prompt
plus private rank-four factors. Only the shared prompt is sample-weighted
and broadcast; G/U use the shared prompt and P retains the local factors.
The official SGD/contrastive recipe is adapted to pre-answer LLM features,
with a frozen no-soft-prompt reference. This feature adaptation and the
choice to freeze the projector are explicit in [VLM FedPGP](docs/VLM_FedPGP.md).

TRIP-LLaVA† (`trip_vlm`) freezes CLIP, the complete projector, and Mistral.
Only a bank of 4 input prompt experts with 4 tokens each is trained, matching
PromptFL's current 16-token parameter budget. Frozen CLIP tokens drive capacity
clustering and Hungarian matching to static orthogonal keys. Training uses
answer CE plus the requested `KL(prompt || frozen base)` VQA anchor, and the
official per-round AdamW reset with lr=5e-4 and gamma=0.8. Each expert is
sample-weighted and broadcast; G/P/U use the same bank. The reverse KL, budget,
and use of the broadcast model instead of the script's auxiliary Beta/EMA model
are explicit adaptations in [VLM TRIP](docs/VLM_TRIP.md).

FedDAT-LLaVA† (`feddat_vlm`) freezes CLIP and the original Mistral parameters,
training the complete projector and shared/private ReLU adapters after each FFN.
The official reduction factor16 gives width256 for Mistral-7B. Training uses
three forwards and two sequential updates per batch, per-round AdamW reset
(lr=1e-4, betas=(0.9,0.98), wd=0.01), and the source warmup/linear schedule.
Only the shared adapter/projector are averaged equally; client round-start
teacher copies are retained and checkpointed separately. G/U use the shared
branch; P uses the DAT branch. The paper/image KL direction differs from the
released function; this choice and all LLaVA adaptations are documented in
[VLM FedDAT](docs/VLM_FedDAT.md). Historical FedDAT checkpoints are incompatible.

C2A-LLaVA† (`c2a_vlm`, w/o label embedding) freezes CLIP and the original
Mistral weights. One shared factorized hypernetwork generates a bottleneck
adapter after every FFN; the projector is fully trained. Image/question
prefixes supply context, excluding all gold answers. Hypernetwork parameters
and the projector are averaged by training QA count. The official code recipe
uses r=16, embedding size8, factor size32, and per-round AdamW lr=3e-4,
wd=0.01 with no scheduler. G/P use the same broadcast model and input batches;
context-dependent adapters require no private model state. Causal conditioning,
batched generation and paper/code differences are explicit in
[VLM C2A](docs/VLM_C2A.md).

FedSDAF-LLaVA† (`fedsdaf_vlm`) trains shared invariant and private aware GELU
adapters after every Mistral FFN, plus the full projector. CLIP and original
Mistral weights remain frozen. Source reduction4 gives width1024; source SGD
uses lr=1e-3, momentum0.9, wd=5e-4 and persistent StepLR. Four forwards alternate
two answer-token CE+KL updates per batch. Paper Eq.6 sample-weighted averaging
replaces the source's defective zero-delta server step; shared SCAFFOLD controls
are corrected and counted in communication. DA remains private, G/U use DI,
and P uses broadcast DI with local DA. This is an explicit paper/code adaptation,
not the released GA extension; defaults, costs and differences are documented in
[VLM FedSDAF](docs/VLM_FedSDAF.md).

Selective Layer FT-LLaVA† (`selectivelayer_vlm`) dynamically selects original
Mistral decoder blocks from source-client training gradients. CLIP, embeddings,
final norm and lm_head stay frozen; the full projector always trains. Each block
is sample-weighted over its selecting clients, then the updated union is broadcast
to all clients. Source defaults use SGD lr=0.01, no momentum/decay, one selected
block and reselection each round. The source default lambda=0 disables the joint
agreement penalty; nonzero `--sel_balance` enables it. Full-block gradient probing
adds a training-data pass and can require substantial memory, despite the small
SGD budget. Defaults versus the paper's QA settings, source fixes, communication
and resume behavior are documented in [VLM Selective Layer FT](docs/VLM_Selective_Layer_FT.md).

SubFLOT‡-LLaVA† (`subflot_vlm`) follows the supplied structured adaptation:
compact OT distances between global and historical weights select original
attention/MLP modules under a parameter budget (default 5% of the LLM, plus the
full projector). CLIP, embeddings, all RMSNorms and lm_head remain frozen.
Source proximal SGD uses lr=0.01, mu=0.5 and global/history mixing alpha=0.5.
Modules are averaged over their selecting clients; personalized dispatches
after aggregation define P, while G/U use the canonical global model.
This replaces neuron pruning/OTA and retains the full 7B forward path.
Global-union synchronization and personalized anchors are both counted in
communication. Sources, SAR coefficient differences and the reconstruction
choices are documented in [VLM SubFLOT](docs/VLM_SubFLOT.md).

FedAvg + SPIDER‡ (`spider_vlm`) trains the original last two decoder blocks
and full projector, with CLIP and all other parameters frozen. Each AdamW
step uses the source's cumulative-gradient importance mask and immutable
pretrained anchor; all candidate tensors are sample-weighted by FedAvg.
LLM/projector learning rates are 2e-4/2e-5. Source-code defaults, the paper's
different gradient-momentum description, FP32 master updates, dense
communication accounting and the federated adaptation are documented in
[VLM SPIDER](docs/VLM_SPIDER.md).

CLIP uses one serial task queue per GPU, distributing method/fold pairs across
GPUs. VLM runs methods sequentially: PEFT distributes clients over the listed
GPUs; full FedAvg trains clients serially on the first listed GPU.
An omitted GPU argument uses `CUDA_VISIBLE_DEVICES`, or GPU 0 if unset.

Activate the appropriate Python environment first, or set `CLIP_PYTHON` /
`VLM_PYTHON` to an interpreter path. CLIP defaults to `/data/zlh/databases/`;
set `CLIP_DATA_ROOT` to the parent of `fed-isic2019/`, `FedGDR/`,
`camelyon17_v1.0/`, or `FL-COVID-XR/` as appropriate. VLM paths use `VLM_DATA_ROOT`
and `VLM_MODEL`. Output roots and seeds are configurable via `CLIP_SAVE_DIR`,
`CLIP_SEED`, `VLM_SAVE_DIR`, and `VLM_SEED`.

Camelyon17 now requires a fixed patient-disjoint split targeting 80/10/10.
Prepare it once with `python tools/prepare_camelyon17_split.py --root /data/zlh/databases/camelyon17_v1.0`.
All methods, seeds and folds reuse this audited manifest; old image-level split
checkpoints are incompatible. See [preparation and leakage checks](docs/CAMELYON17_SPLIT.md).
Its launcher uses the separate output root `CLIP_v3/Camelyon17_patient_80_10_10/`.

GDRBench keeps each source's official `train.txt` intact and splits `crossval.txt`
into stratified validation/test halves (approximately 80/10/10 overall).
The split seed is fixed at 0, independent of training seeds and held-out folds.
The held-out domain uses all its images for U. Old split checkpoints are incompatible;
the default output root is `CLIP_v3/GDR_official_train_crossval_halves/`.
See [counts, provenance and split limitations](docs/GDR_SPLIT.md).

All launchers use 200 maximum rounds, one local epoch by default (CLIP FedSelect
uses the two-pass LocalAlt exception above), evaluation every five
rounds, patience eight, and at least 50 training rounds. Batch size is 32 for CLIP
and 16 for VLM. Method-specific optimizer settings remain in the algorithms and
learning rates/structural settings in each launcher.
Slurm can submit these same scripts directly with cluster-specific `sbatch`
resource options. The environment setup
utility is at `tools/setup_vlm_env.sh`; the optional GPU diagnostic is at
`tests/test_parallel_gpu.sh`. Historical upload scripts are archived.

For the prepared H20 VLM environment, run `source tools/activate_vlm_env.sh`.
See [environment, local weights and offline GPU verification](docs/VLM_ENVIRONMENT.md)
for the pinned dependencies, compatibility settings and required dataset layout.
Run `python -u tools/run_vlm_suite.py --root VLM_new --gpu 0` in that environment
to queue the nine LoRA/Prompt/Adapter methods with per-method artifacts and live
summary tables. See [suite usage and recording policy](docs/VLM_ENVIRONMENT.md#九方法实验队列).

## Results

CLIP logs and per-fold outputs are under each launcher's `CLIP_v3/` dataset
directory (GDR and Camelyon17 use the split-specific roots above).
Each launcher refreshes `results.md` and `results.html` in its output directory
after its selected tasks finish successfully. The VLM benchmark launcher defaults
to `VLM_v3/`; the nine-method suite defaults to `VLM_new/<algorithm>/` and refreshes
`results.md`, `results.csv`, and `results.json` in `VLM_new/` during training.
Historical root-level `results_*.md` / `results_*.html` reports are preserved in
`archive/reports/`. Raw experiment directories and checkpoints remain in place.

```bash
# Read-only progress and scores, or refresh periodically
python tools/aggregate_results.py --save_dir CLIP_v3/ISIC --folds 6 --print
python tools/aggregate_results.py --save_dir CLIP_v3/ISIC --folds 6 --watch --interval 10

# Write reports inside the selected dataset output directory
python tools/aggregate_results.py --save_dir CLIP_v3/ISIC --folds 6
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

The [2026-09-24 CLIP cleanup archive](archive/retired_clip_20260924/README.md)
preserves retired method files and pre-cleanup snapshots of shared files.
The [2026-09-25 VLM cleanup archive](archive/retired_vlm_20260925/README.md)
preserves seven retired algorithms and the pre-cleanup VLM model snapshot.
Datasets, raw results and checkpoints remain in their original locations.

## Project Structure

```
alg/           # Federated learning algorithms
network/       # Model definitions (BiomedCLIP and LLaVA-Med)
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
