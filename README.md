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

The study uses a Firefly telemetry dataset of 67,244,519 network flows
reconstructed from October 7–14, 2026. Each record includes flow timestamps,
start and end RTT measurements, and network metadata such as IP addresses and
ports. This dataset is not publicly available.

If you have access to the original dataset, place `flows.parquet` and
`splits.json` in `student_dataset/`. Use the original split definitions for
the comparison.

We trained each model with seeds **42, 43, 44, and 45** and evaluated on the same
chronological test split of **10,086,493 flows**. The MLP had the lowest mean
absolute error (MAE) at **4.012 ms**, followed by the masked autoencoder at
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

When the job finishes, look in `data/meluxina-JOBID/`.

- `report.csv` gives the mean and sample standard deviation of MAE and RMSE.
- `per_seed.csv` gives the scores for each seed and split.
- `run.json` records the Git revision, settings, seeds, and split metadata.

## Project layout

```text
CERN_RTT_Prediction/
├── config/                # Model settings, tuning, and comparison seeds
├── processing/            # Shared preprocessing, batch readers, and metrics
├── architecture/          # Shared transformer layers and model builders
├── MLP/                   # Supervised baseline and tuning
├── autoencoder/           # Masked pretraining and frozen regression probes
├── T_JEPA/                # T-JEPA training, evaluation, and sweeps
├── experiments/           # MLP sample studies and the Tiny JEPA prototype
├── scripts/               # Launcher settings and training benchmarks
├── tests/                 # Automated tests
├── notebooks/             # Data and model exploration
├── docs/                  # Workflow guides and audit notes
├── results/               # Results tables and reproduction notes
├── report/                # Compiled project report
├── submit_meluxina.sh     # Slurm launcher
├── pyproject.toml         # Project and development dependencies
├── uv.lock                # Locked Python environment
├── student_dataset/       # Local Firefly data (ignored by Git)
└── data/                  # Local caches, checkpoints, and run outputs (ignored by Git)
```

## Tests

The automated suite uses synthetic data and runs without access to the Firefly
telemetry dataset.

```sh
uv run --locked python -m pytest -q tests
```

For a shorter CPU check, run the T-JEPA smoke test.

```sh
uv run --locked python -m pytest -q tests/test_jepa_sweep.py::test_sample_is_prepared_once_for_all_seeds
```
