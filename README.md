# CERN_RTT_Prediction

Predict changes in round-trip time (RTT) from network flow metadata. Compare a
supervised MLP, a masked autoencoder, and T-JEPA on the same prepared splits.

## Repository layout

```text
CERN_RTT_Prediction/
├── config/                # Model settings, tuning, and comparison seeds
├── processing/            # Shared data preparation, batch readers, and metrics
├── architecture/          # Shared transformer layers and model builders
├── MLP/                   # Supervised baseline and tuning
├── autoencoder/           # Masked pretraining and frozen regression probes
├── T_JEPA/                # T-JEPA training, evaluation, and sweeps
├── experiments/           # MLP sample studies and the Tiny JEPA prototype
├── scripts/               # Launcher settings and training benchmarks
├── tests/                 # Unit tests, smoke tests, and pipeline checks
├── notebooks/             # Data and model exploration
├── docs/                  # Workflow guides, audit notes, and figures
├── results/               # Results tables and reproduction notes
├── report/                # Compiled project report
├── submit_meluxina.sh     # Slurm launcher for smoke, benchmark, and full runs
├── pyproject.toml         # Project and development dependencies
├── uv.lock                # Locked Python environment
├── student_dataset/       # Local course release (ignored by Git)
└── data/                  # Local caches, checkpoints, and run outputs (ignored by Git)
```

## Set up and test locally

Install Python 3.12 and uv. Run from the repository root.

```sh
uv sync --locked
uv run --locked python -m pytest -q tests
```

Pytest collects both pytest functions and `unittest` test cases. The test suite
uses synthetic data. The standalone `tests/test_full_jepa.py` script uses the
course dataset.

### CPU smoke check

```sh
uv run --locked python -m pytest -q tests/test_jepa_sweep.py::test_sample_is_prepared_once_for_all_seeds
```

The check generates one training flow and one validation flow. It prepares the
sample once, then runs one T-JEPA pretraining epoch and one probe epoch for each
of two seeds. It checks that the temporary output contains one prepared cache
and a `runs.csv` with two validation results.

## MeluXina

Run these commands from the repository root with the raw release in
`student_dataset/`. Replace `ACCOUNT` with your MeluXina project account.
For email notifications, add `--mail-user=YOUR_EMAIL --mail-type=BEGIN,END,FAIL`
before the script path. Keep personal settings out of the shared script.

```bash
# End-to-end check on a small sample with one GPU
sbatch -A ACCOUNT -q test -t 00:30:00 -n 1 -c 4 --mem=16G submit_meluxina.sh --smoke
# One GPU, one million training rows and 100,000 validation rows
sbatch -A ACCOUNT -t 02:00:00 -n 1 --mem=96G submit_meluxina.sh --benchmark
# Full run, one GPU each for seeds 42, 43, 44 and 45
sbatch -A ACCOUNT submit_meluxina.sh
```

The benchmark writes `data/meluxina-benchmark-JOBID/benchmark.csv`. It times one
pretraining epoch and one frozen probe epoch per model and batch size on a
shared sample. It records peak GPU memory and validation MAE. It skips test
evaluation. Larger batches reduce optimizer updates, so check validation
performance before changing the defaults. AE pretraining uses 2,048 rows per
batch and the AE probe uses 128. Both T-JEPA stages use 1,024. To override
the production settings at submission, set `RTT_AE_BATCH_SIZE` for AE
pretraining or `RTT_JEPA_BATCH_SIZE` for T-JEPA.

For the full run, follow `slurm-JOBID.out` and
`data/meluxina-JOBID/seed-*/training-JOBID.log`. Progress includes rows per
second and estimated minutes remaining in the current pass. The job keeps
frozen train and validation embeddings in host RAM, about 8 GB per AE worker
or 23 GB per T-JEPA worker at full scale. All seeds share the prepared Parquet
cache. Each worker computes its own frozen embeddings.

Submit a full run from a clean checkout. [config/t-jepa.yaml](config/t-jepa.yaml)
sets the runtime and T-JEPA options. The same directory contains the MLP and
autoencoder settings and the final seed list in `ae_comparison.yaml`.

Keep these three files together in the run output directory when archiving results.

- `run.json` records the run mode, Git revision, resolved settings including batch-size
  overrides, settings file hashes, seeds, preprocessing hash, and prepared split IDs and counts.
- `per_seed.csv` records each validation and test score with its seed and split ID.
- `report.csv` summarizes those scores across seeds.

The current schema has 15 features. Use a fresh output directory after
changing preprocessing or batch sizes.
To continue an interrupted full run, resubmit the same revision and settings
with `RTT_OUTPUT_DIR="$PWD/data/meluxina-JOBID"` set to the original directory.
Use the original Git revision to resume jobs launched before the manifest change.
Completed stages are reused. Both pretrainers resume at epoch boundaries.
An interrupted AE probe starts again from the selected encoder.

## Local runs

Place `flows.parquet` and `splits.json` in `student_dataset/`, then run the
commands from the repository root. Prepare the data once and reuse the same
cache under `data/` when comparing the three models.

- **Supervised MLP.** Prepare the cache, train the baseline, or tune it on validation. [MLP guide](docs/mlp-baseline.md)
- **Masked autoencoder.** Pretrain the encoder, then freeze it and train a regression probe. [Pretraining](docs/autoencoder-pretraining.md) · [Frozen probe](docs/autoencoder-probe.md)
- **T-JEPA.** Pretrain the encoder and train the regression head. Use the sweeps to compare learning rates and encoder sizes on validation. [Training](docs/t-jepa-pipeline.md) · [Learning-rate sweep](docs/t-jepa-learning-rate-sweep.md) · [Architecture sweep](docs/t-jepa-architecture-sweep.md)

The sample-based Tiny JEPA prototype has its own preparation and training
commands. The zero end-RTT audit reproduces the count of flows with an end RTT
of exactly zero. [Tiny JEPA](docs/tiny-jepa.md) · [Zero end-RTT audit](docs/zero-end-rtt-audit.md)

### Results and reproduction

- The validation pilot records the code revision, sample sizes, seeds, settings, and commands for the three-model comparison. [Validation pilot](results/pilot-2026-12-14/README.md)
- The held-out test notes give the final scores across four seeds and link to the MeluXina job log. [Held-out test results](results/full-test/README.md)
- The results index also links to earlier sweeps and comparisons. [Results index](results/README.md)
