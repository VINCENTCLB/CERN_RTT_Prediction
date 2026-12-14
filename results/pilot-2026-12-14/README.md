# Validation pilot · 14 December 2026

[Score summary](summary.csv) · [Each seed](by_seed.csv) · [Plot](comparison.png) · [LaTeX table](table.tex) · [Results index](../README.md)

## Report use

The following text fits the preliminary experiments section.

> We compared three models on a shared sample of 1,024 training and 256 validation flows. Across three seeds, the supervised MLP achieved the lowest mean validation MAE (1.999), followed by the masked autoencoder (2.191) and T-JEPA (2.268). The same validation set was used for checkpoint selection. Different pretraining budgets and the small sample limit how far this ranking generalizes.

The table includes MAE and RMSE with sample standard deviations. Copy [table.tex](table.tex) into the report project or, when both folders are present and compiling from `report/`, use `\input{../results/pilot-2026-12-14/table.tex}`. Keep the table separate from full-test results.

## Protocol

All nine CPU runs used [main at 70bf6ab](https://github.com/VINCENTCLB/CERN_RTT_Prediction/tree/70bf6abf6c73f54a8df772bc1b9202b46f1a9cf4), Python 3.12 and PyTorch 2.15.0. The input cache held training and validation data only. The sampler applied a 1-in-1,000 hash filter before limiting the rows in each time split. Sampling seeds were 42 for training and 43 for validation. Model seeds were 42, 43 and 44.

| Model | Model settings | Training |
| --- | --- | --- |
| Supervised MLP | Category embedding 8, hidden width 32 | MAE loss, learning rate 0.001, zero dropout and weight decay |
| Masked autoencoder | Width 32, one layer, four heads, mask ratio 0.30 | Three pretraining epochs at 0.001, then a frozen-encoder probe at 0.003 |
| T-JEPA | Encoder width 96, two layers, 12 heads. Predictor width 48, two layers, four heads | Three pretraining epochs at 0.001, then a frozen target encoder and regression head at 0.001 |

Each supervised stage used batches of 128, at most eight epochs and patience three. We selected the checkpoint with the lowest validation MAE for each seed. In [by_seed.csv](by_seed.csv), `rows` counts validation flows and `best_epoch` refers to the supervised stage. The repository's paired comparison check confirmed matching seeds, validation pair ID, preprocessing hash, split and row count across all three models. No test data entered this pilot.

## Reproduce the sample and the runs

Run from the repository root at the linked revision. These commands create fresh local outputs under `data/`. Preparation scans the original course dataset and generates new file-pair IDs. Reuse the resulting cache across all three models.

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
uv run --locked python - <<'PY'
from pathlib import Path
import yaml
from T_JEPA.run_JEPA import JepaExperimentConfig, JepaPipelineRunner

root = Path("data/pilot-dec14")
root.mkdir(parents=True, exist_ok=False)
cfg = JepaExperimentConfig(
    dataset_dir=Path("student_dataset"), output_dir=root,
    seed=42, sample_train_rows=1024, sample_val_rows=256,
    sample_hash_threshold=1, include_test=False, save_plots=False, device="cpu",
)
JepaPipelineRunner(cfg).prepare_cache()
mlp = yaml.safe_load(Path("configs/mlp.yaml").read_text())
mlp.update(batch_size=128, epochs=8)
(root / "mlp.yaml").write_text(yaml.safe_dump(mlp))
PY

root=data/pilot-dec14
for seed in 42 43 44
do
  uv run --locked python -m MLP.train --data-dir "$root/prepared_cache" --config "$root/mlp.yaml" --output-dir "$root/mlp-$seed" --seed "$seed" --device cpu
done
uv run --locked python -m autoencoder.experiment --data-dir "$root/prepared_cache" --output-dir "$root/ae" --seeds pilot --device cpu
uv run --locked python -m T_JEPA.sweep --prepared-dir "$root/prepared_cache" --output-dir "$root/jepa" --pretrain-lrs 0.001 --seeds 42 43 44 --device cpu
```

Use the MLP and autoencoder `results.json` files and the T-JEPA `runs.csv` file. Compute the arithmetic mean and sample standard deviation of each metric across seeds for each model. Keep this sample separate from the [previous pilot](../archive-2026-12-13/README.md), which used different validation flows and earlier model code.
