# Held-out test results

The [report draft at 2c93044](https://github.com/VINCENTCLB/CERN_RTT_Prediction/blob/2c930448462133ae1c01491f189c7c6e64814e7f/report/main.tex#L131-L152) gives the following status for **10,086,493 eligible test flows**. The draft is the source for this status. This folder contains no new full-test runs.

| Model | Status in the draft |
| --- | --- |
| Zero change, training median and supervised MLP | Scores are in the [predictive performance table](https://github.com/VINCENTCLB/CERN_RTT_Prediction/blob/2c930448462133ae1c01491f189c7c6e64814e7f/report/main.tex#L136-L152) |
| Masked autoencoder | Awaiting full-test metrics |
| T-JEPA | Awaiting full-test metrics |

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
