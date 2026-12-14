# T-JEPA validation sweep

Run from the repository root with Python 3.12. Use a new output directory for
each sweep. The commands below use uv and the branch's lockfile.

## One shared cache

Start with a cache from the shared preprocessing pipeline. It needs
`preprocessor.json`, plus the features and targets Parquet files for train and
validation. The sweep sets `include_test=False` before opening any loaders,
even when the cache contains test files. Each run loads the checkpoint with
the lowest validation MAE before recording MAE and RMSE in source RTT units.
Each feature file and its target file must share the same `pair_id` and `split`
in their Parquet metadata. Regenerate older caches that lack these fields.

```bash
uv run --locked python -m T_JEPA.sweep --prepared-dir data/prepared --output-dir data/jepa-sweep --seeds 42 43 44 --pretrain-lrs 0.001 0.0003 0.003
```

The defaults run the tiny encoder with a frozen target encoder for the RTT
probe, batch size 128, three pretraining epochs and up to eight probe epochs
(patience 3). Only the model seed and pretraining learning rate vary in
this grid. Use `--batch-size`, `--pretrain-epochs` and `--finetune-epochs` to
adjust the budget. The default device is CUDA when available and CPU otherwise.

For a one-run GPU check before scheduling the grid, use a small prepared
cache. The optional plots require Matplotlib on this branch.

```bash
uv run --locked --with matplotlib python -m T_JEPA.sweep --prepared-dir data/prepared-small --output-dir data/gpu-check --device cuda --seeds 42 --pretrain-lrs 0.001 --pretrain-epochs 1 --finetune-epochs 1 --plots
```

## Starting from raw data

To draw a fresh sample, supply `--dataset-dir` in place of `--prepared-dir`.
The existing sampler prepares 2,000 training and 500 validation rows once,
using data seeds 42 and 43 respectively. Reuse the resulting
`data/jepa-sample/prepared_cache` for the other models to compare the same flows.

```bash
uv run --locked python -m T_JEPA.sweep --dataset-dir student_dataset --output-dir data/jepa-sample --device cpu
```

## Outputs

- `runs.csv` lists the split sizes, preprocessor hash, seed, rate, best epoch,
  stopping epoch, device and validation scores for each run.
- `summary.csv` ranks rates by mean validation MAE. Standard deviations are
  across seeds with one degree of freedom removed. They are blank for one seed.
- `lr-<rate>/validation.json` holds per-seed records for paired comparisons.
  Confirm that all models use the same prepared rows before comparing.
- `lr-<rate>/seed-<seed>/` contains the original runner's configuration,
  histories, checkpoints, results and optional plots. Each job saves its own
  artifacts as it finishes. Both CSV files are written after the entire grid.

To test the sweep and the original single-run evaluation path, run

```bash
uv run --locked --with pytest python -m pytest -q tests/test_jepa_sweep.py tests/test_jepa_best_checkpoint_eval.py
```
