# Full MLP baseline

Run from the repository root:

```powershell
python -m MLP.prepare --dataset-dir student_dataset --output-dir data/new_full_mlp
python -m MLP.train --data-dir data/new_full_mlp --output-dir data/new_MLP-smoothl1
python -m MLP.train --data-dir data/new_full_mlp --output-dir data/new_MLP-mae --loss mae
python -m MLP.train --data-dir data/new_full_mlp --output-dir data/new_MLP-decay --loss mae --weight-decay 0.0001
```

Preparation writes `source.parquet`, `preprocessor.json`, `preparation.json`, and
aligned `*_features.parquet` and `*_targets.parquet` files for train, validation,
and test. It refuses to overwrite an existing output directory. These local files
are ignored by Git.

The model uses start RTT, UTC time, IP prefixes, ports, CRIC fields, application,
experiment, activity, IP version, and reporting host. Numeric scaling, target
scaling, and category vocabularies use eligible training rows only. Missing
categories use ID 0; categories unseen in training use ID 1. Labels with zero or
invalid end RTT are excluded. Train and validation labels must be available by
their split cutoff; valid released test labels are evaluated after training.

Training reads bounded Parquet batches on CPU. It saves `last.pt` after each
epoch and `best.pt` when validation MAE improves. If interrupted, use:

```powershell
python -m MLP.train --data-dir data/new_full_mlp --output-dir data/new_MLP-smoothl1 --resume
```

The saved runs are in `data/MLP-smoothl1/`, `data/MLP-mae/`, and
`data/MLP-decay/`. `results.json` contains full validation and test MAE/RMSE for the MLP, zero
change, and training-median predictions. Once results exist, use a new output
directory for another run. The full dataset may take many hours on CPU.
CRIC enrichment availability at prediction time and physical RTT units still
need confirmation before interpreting this as a deployment result.

## Loss comparison

On a fixed sample of 300,000 training rows and 92,413 validation rows, the
32-unit model with all 15 categorical fields reached MAE 1.862 with MAE loss,
compared with 1.945 using SmoothL1 loss. A 64-unit SmoothL1 model reached
1.943; a model using only application, experiment, activity, and IP version
reached 1.978. Samples were drawn from 24 random Parquet row groups per split.
Only train and validation rows were used for this choice.

Full training selected the lowest validation MAE among eight epochs. The MAE
loss model selected epoch 4. Results in the original RTT units:

| Model | Validation MAE | Validation RMSE | Test MAE | Test RMSE |
| --- | ---: | ---: | ---: | ---: |
| SmoothL1 MLP | 1.812 | 24.555 | 4.182 | 228.649 |
| MAE MLP | 1.804 | 25.009 | 4.016 | 228.501 |
| Zero change | 3.950 | 25.378 | 6.442 | 228.577 |
| Training median | 3.204 | 25.186 | 5.235 | 228.509 |

The MAE model improves test MAE and slightly improves test RMSE over the
original MLP. Validation RMSE is worse, so these metrics should stay separate
when comparing models. The large gap between validation and test RMSE suggests
rare test-label outliers; no test rows were used to select the MAE model.

## Regularization sample

The sample training and validation MAE curves below show five settings from the
regularization sweep. The CSV at `data/regularization_trials.csv` also records a
combined dropout and weight-decay trial that is not shown in this figure.

![Sample training and validation MAE for five regularization settings](figures/regularization_trials.png)

With Adam weight decay `0.0001`, the MAE model selected epoch 4 from six full
epochs. Its validation MAE/RMSE were 1.787/24.905 and its test MAE/RMSE were
3.989/228.513. The weight-decay sweep is in `MLP/experiments/regularization.py`;
the full run's checkpoints, logs and plots are in `data/MLP-decay/`.
