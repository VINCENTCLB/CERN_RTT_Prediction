# Self-Supervised Representations for Predicting RTT Changes in Network Flows

**Vincent Coulombeau, Jiayi Fang, and Aurore Ruobing Zhang**

We predict how much network round-trip time (RTT) changes over a Firefly flow
using only information available at its start. The project compares a supervised
multilayer perceptron (MLP), a masked autoencoder, and T-JEPA.

## Setup

Install Git, Python 3.12, and `uv`. Clone the repository and install the locked
dependencies.

```sh
git clone https://github.com/VINCENTCLB/CERN_RTT_Prediction.git
cd CERN_RTT_Prediction
uv sync --locked
```

## Reproduce the reported results

### Data access

The study uses a Firefly telemetry dataset of 67,244,519 network flows
reconstructed from October 7–14, 2026. Each record includes flow timestamps,
start and end RTT measurements, and network metadata such as IP addresses and
ports. This dataset is not publicly available.

Our host lab shared the dataset and can grant access. Reproducing the full
results requires authorized access to the original Firefly extract and its
split file. If you already have the files, place `flows.parquet` and
`splits.json` in `student_dataset/` at the repository root. Use the original
split definitions for the comparison. The synthetic tests below run
independently of these files.

### Data preparation and features

The Slurm launcher prepares the data automatically. To build the cache
separately, run the preparation command from the repository root.

```sh
uv run --locked python -m MLP.prepare --dataset-dir student_dataset --output-dir data/prepared-full
```

[Feature generation](processing/feature_builder.py) assigns flows to
chronological train, validation, and test splits by start time using
`splits.json`. It excludes zero or non-finite end RTT, non-finite RTT changes,
and invalid time intervals. Training and validation flows must also finish by
their split cutoff. The target is end RTT minus start RTT, in milliseconds.

The models use 15 start-of-flow features, including transformed start RTT and
ports, cyclic UTC time features, IP prefixes, and categorical metadata.
[Preprocessing](processing/preprocessor.py) fits scaling and category
vocabularies on the training split, then applies the fitted state to validation
and test. The cache contains `preprocessor.json`, `preparation.json`, and
matched feature and target Parquet files for each split. [Cache and split guide](docs/t-jepa-pipeline.md)

After eligibility filtering, the expected split sizes are:

| Split | Number of flows |
| --- | ---: |
| Training | 46,678,966 |
| Validation | 9,992,840 |
| Test | 10,086,493 |

These counts provide a consistency check when reproducing
the reported experiments on the original Firefly dataset.

### Model training and evaluation

| Model | Reproduction guide | Final settings |
| --- | --- | --- |
| Supervised MLP | [Preparation, training, and tuning](docs/mlp-baseline.md) | [MLP config](config/mlp.yaml) |
| Masked autoencoder | [Masked pretraining](docs/autoencoder-pretraining.md) and [frozen regression probe](docs/autoencoder-probe.md) | [Encoder config](config/ae_pretrain.yaml) and [probe config](config/ae_probe.yaml) |
| T-JEPA | [Masked representation prediction and frozen regression head](docs/t-jepa-pipeline.md) | [T-JEPA config](config/t-jepa.yaml) |

The validation protocol used one fixed chronological train, validation, and
test partition for all four seeds. The autoencoder retained the encoder with
the lowest validation reconstruction loss, and T-JEPA used the target encoder
from the end of pretraining. All three models selected the regression
checkpoint with the lowest validation MAE before scoring the held-out test
flows. The preliminary sweeps also used validation data for comparisons.
[Learning-rate sweep](docs/t-jepa-learning-rate-sweep.md) · [Architecture sweep](docs/t-jepa-architecture-sweep.md)

Across seeds **42, 43, 44, and 45**, the test split contained **10,086,493 flows**
for every run. The MLP had the lowest mean absolute error (MAE) at **4.012 ms**,
followed by the masked autoencoder at
4.161 ms and T-JEPA at 4.313 ms. The training-median baseline had the lowest
root mean square error (RMSE) at 228.509 ms. [Project report](report/main.pdf)

### MeluXina

To finish the comparison within the project deadline, we ran the four seeds in
parallel on MeluXina, with one GPU per seed. Our lab host, Carmen Misa Moreira,
introduced the shared Slurm launcher in [commit 3268211](https://github.com/VINCENTCLB/CERN_RTT_Prediction/commit/326821183530c5c6bf1a47626ebfcaa9edf6b299).

From a clean checkout on MeluXina, replace `ACCOUNT` with your Slurm project
account and submit the job.

```bash
sbatch -A ACCOUNT submit_meluxina.sh
```

The launcher prepares one shared cache, trains all three models for each seed,
and evaluates the checkpoints selected on validation. It reads the four seeds
from the `final` entry in [config/ae_comparison.yaml](config/ae_comparison.yaml).
To reuse a cache built separately, pass its directory when submitting the job.

```bash
RTT_PREPARED_DIR="$PWD/data/prepared-full" sbatch -A ACCOUNT submit_meluxina.sh
```

When the job finishes, look in `data/meluxina-JOBID/`.

- `report.csv` gives the mean and sample standard deviation of MAE and RMSE.
- `per_seed.csv` gives the scores for each seed and split.
- `run.json` records the Git revision, settings, seeds, and split metadata.

The final comparison was recorded as MeluXina job `5578378`,
using code revision `b99c8b7`. The experiment ran on four
NVIDIA A100 GPUs (40 GB each) with PyTorch 2.15.0+cu132
and took 2 h 34 min 56 s, including data preparation.

The original execution log is available in
[slurm-5578378.out](slurm-5578378.out).
Minor numerical differences may occur across hardware
and software environments.

### Model checkpoints

Pretrained weights are not included in this repository. The launcher trains
them from the original data and writes model artifacts under `seed-SEED/`
inside the run directory. The masked autoencoder's pretrained encoder is
`ae/pretrain/best.pt`, and T-JEPA's pretraining checkpoint is
`jepa/pretrain_last.pt`. The validation-selected checkpoints for regression
are `mlp/best.pt`, `ae/probe/best.pt`, and `jepa/best.pt`. Keep the matching
prepared cache with these checkpoints.

## Project layout

Directories end with `/` and appear above the files at the repository root.

```text
CERN_RTT_Prediction/
├── config/                 # Experiment settings, tuning grids, and seeds
├── processing/             # Shared data preparation, Parquet readers, and metrics
├── architecture/           # Shared transformer layers and model builders
├── MLP/                    # Supervised baseline and tuning
├── autoencoder/            # Masked pretraining and frozen regression probes
├── T_JEPA/                 # T-JEPA training, evaluation, and sweeps
├── experiments/            # MLP sample studies and the Tiny JEPA prototype
├── scripts/                # MeluXina launcher helpers and training benchmarks
├── tests/                  # Automated tests
├── docs/                   # Workflow guides and audit notes
├── results/                # Results tables and reproduction notes
├── report/                 # LaTeX source, figures, and compiled report
├── data exploration.ipynb  # Firefly data exploration
├── submit_meluxina.sh      # Slurm entry point for the full comparison
├── pyproject.toml          # Python dependencies and development tools
├── uv.lock                 # Locked environment for the main workflows
└── requirements.txt        # pip dependencies for the Tiny JEPA prototype
```

Keep the Firefly input files in `student_dataset/` and generated caches,
checkpoints, and run outputs in `data/`. Git ignores both directories.

## Tests

The automated suite uses synthetic data and runs without access to the Firefly
telemetry dataset.

```sh
uv run --locked python -m pytest -q tests
```
