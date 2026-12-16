# CERN_RTT_Prediction

Predict changes in round-trip time (RTT) from network flow metadata. Compare a
supervised MLP, a masked autoencoder, and T-JEPA on the same prepared splits.

## Repository layout

```text
CERN_RTT_Prediction/
├── processing/                     # Shared flow preparation, readers, and training helpers
│   ├── prepare.py                   # Build full train, validation, and test caches
│   ├── prepare_sample.py            # Select eligible flows for sampled runs
│   ├── feature_builder.py           # Build features and apply label eligibility rules
│   ├── preprocessor.py              # Fit preprocessing on training rows
│   ├── feature_batches.py           # Read feature-only Parquet batches
│   └── zero_rtt_audit.py            # Count exact-zero end RTT by split, site, and application
├── architecture/                   # Shared transformer layers and model builders
├── MLP/                            # Supervised baseline, training, and tuning
│   └── experiments/                # IP-prefix and regularization studies
├── autoencoder/                    # Masked pretraining, frozen probes, and result comparison
├── T_JEPA/                         # Pretraining, regression, and evaluation
│   ├── run_JEPA.py                  # Main T-JEPA command
│   ├── config.py                    # Experiment settings and defaults
│   ├── sweep.py                     # Pretraining learning-rate sweep
│   └── architecture_sweep.py       # Encoder width and depth sweep
├── experiments/
│   └── tiny_jepa/                   # Kora prototype with its own preparation and training
├── configs/                        # YAML settings for the MLP and autoencoder
├── scripts/
│   └── benchmark_training.py       # Measure training time, memory, and validation error
├── tests/                          # Unit tests and pipeline checks
├── notebooks/                      # Data exploration and model notebooks
├── docs/                           # Workflow guides, audit notes, and figures
├── results/                        # Results tables and reproduction notes
│   ├── archive-2026-12-13/           # Earlier T-JEPA sweeps
│   ├── pilot-2026-12-14/             # Three-model validation pilot
│   └── full-test/                    # Held-out test notes
├── report/                         # Compiled report
├── student_dataset/                # Local course release (ignored by Git)
├── data/                           # Local caches, checkpoints, and run output (ignored by Git)
├── submit_meluxina.sh              # Slurm launcher for smoke, benchmark, and full runs
├── slurm-5578116.out               # Recorded MeluXina job log
├── slurm-5578378.out               # Recorded final MeluXina run
├── pyproject.toml                  # Project and development dependencies
├── uv.lock                         # Locked Python environment
├── requirements-kora.txt           # Dependencies for the Kora prototype
├── .pre-commit-config.yaml         # Ruff checks for commits
├── .gitignore                      # Local files Git should ignore
├── .idea/                          # IDE settings
├── EPFL Representation Learning Projects 2026 - Group 2.pdf
└── README.md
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

The output directory contains `run.json` with the Git revision, settings
hashes, seeds, and split metadata. `per_seed.csv` and `report.csv` record
validation and test scores. Keep these files together to trace the results.

The current schema has 15 features. Use a fresh output directory after
changing preprocessing or batch sizes.
To continue an interrupted full run, resubmit the same revision and settings
with `RTT_OUTPUT_DIR="$PWD/data/meluxina-JOBID"` set to the original directory.
Completed stages are reused. Both pretrainers resume at epoch boundaries.
An interrupted AE probe starts again from the selected encoder.

## Local runs

Put the course release in `student_dataset/`. Preparation uses `flows.parquet`
and `splits.json` from that directory. Keep the dataset and generated caches
local. Follow the workflow guides for exact commands and outputs.

- Prepare a cache, then train or tune the supervised baseline. [MLP guide](docs/mlp-baseline.md)
- Pretrain T-JEPA, fit the regression head, or compare settings. [Training](docs/t-jepa-pipeline.md) · [Learning-rate sweep](docs/t-jepa-learning-rate-sweep.md) · [Architecture sweep](docs/t-jepa-architecture-sweep.md)
- Pretrain a masked autoencoder and fit a frozen-encoder probe. [Pretraining](docs/autoencoder-pretraining.md) · [Probing](docs/autoencoder-probe.md)
- Run the sample-based Tiny JEPA experiment. [Kora prototype](docs/tiny-jepa.md)
- Reproduce the count of flows with exact-zero end RTT. [Zero end-RTT audit](docs/zero-end-rtt-audit.md)

See the [results index](results/README.md) for published comparisons. The
[validation pilot](results/pilot-2026-12-14/README.md) records the revision,
sample sizes, seeds, settings, and commands. See the
[held-out test notes](results/full-test/README.md) for the separate test-set results.
