# CERN_RTT_Prediction

## Set up and test locally

Install Python 3.12 and uv. Run from the repository root.

```sh
uv sync --locked
uv run --locked python -m pytest -q tests
```

Pytest collects both pytest functions and `unittest` test cases. The tests create
their own data. `tests/test_full_jepa.py` is a separate script that needs the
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
# End-to-end check on a small sample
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
or 23 GB per T-JEPA worker at full scale. Each seed has its own cache. Test
flows are scored separately. Results are in `per_seed.csv` and `report.csv`.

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

- `MLP/` prepares the shared data and runs the [MLP baseline](docs/full_mlp.md).
- `T_JEPA/` runs [T-JEPA training](docs/jepa.md), [learning-rate sweeps](docs/jepa_sweep.md), and [architecture sweeps](docs/jepa_architecture.md).
- `autoencoder/` runs [masked autoencoder pretraining](docs/ae_pretrain.md) and [frozen-encoder probes](docs/ae_probe.md).
- `tiny_jepa/` contains the [Kora prototype](docs/kora_preprocessing_jepa.md).
- `processing/` reads the raw flows, builds features, and checks prepared files.

See the [results index](results/README.md) for published comparisons. The
[validation pilot](results/pilot-2026-12-14/README.md) records the revision,
sample sizes, seeds, settings, and commands. See the
[held-out test notes](results/full-test/README.md) for the separate test-set results.
