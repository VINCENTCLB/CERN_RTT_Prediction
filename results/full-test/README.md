# Held-out test results

MeluXina job 5578378 scored **10,086,493 eligible test flows** per run. The table
gives the mean and sample standard deviation across seeds 42–45. Values come
from the aggregate results printed in the [job log](../../slurm-5578378.out#L86-L91).

| Model | Test MAE (ms) | Test RMSE (ms) |
| --- | ---: | ---: |
| Supervised MLP | 4.0124 ± 0.0430 | 228.5201 ± 0.0292 |
| Masked autoencoder | 4.1611 ± 0.0879 | 228.6233 ± 0.0987 |
| T-JEPA | 4.3128 ± 0.2016 | 228.8631 ± 0.3636 |
| Training median | 5.2363 ± 0.0000 | 228.5092 ± 0.0000 |
| Zero change | 6.4416 ± 0.0000 | 228.5772 ± 0.0000 |

For a new full run, use the [MeluXina command](../../README.md#meluxina). Keep
`run.json`, `per_seed.csv`, and `report.csv` to trace the settings and scores.
The tracked log provides aggregate scores for job 5578378. Recover its original
manifest and per-seed CSV from the cluster output directory if they were retained.

## Adding a completed run

1. Save one score per model and seed in a model-specific file such as `t-jepa/test.csv` or `masked-ae/test.csv`. Add a short note with the code revision, chosen configuration and validation checkpoint rule.
2. Confirm that `split` is `test`. For paired comparisons, check that seeds, row counts, the prepared test pair ID and the preprocessing hash match across models. If a team trained on a subset, record the training count as well.
3. Link the checked CSV in the table above. Include the seed count and the sample standard deviation when reporting multiple seeds. Use the [validation pilot](../pilot-2026-12-14/README.md) only in the preliminary section.

Suggested CSV header

```csv
model,seed,split,train_rows,rows,mae,rmse,best_epoch,pair_id,preprocessor_hash,commit
```

The pair ID identifies a pair of prepared files. Keep individual flow IDs and predictions out of the CSV.

[Back to all results](../README.md)
