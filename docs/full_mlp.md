# Full MLP baseline: IPv4 /16 and IPv6 /24

## Current setup

The model uses one source IP prefix and one destination IP prefix. It uses
IPv4 /16 and IPv6 /24 for both addresses. It also uses eight numeric inputs:
signed-log start RTT, sine and cosine of UTC hour, sine and cosine of UTC
weekday, log source port, log destination port, and a missing-start-RTT flag.
The other nine categorical inputs are source and destination CRIC names and
ASNs, application, experiment, activity, IP version, and reporting host.

The preparation step fits numeric scales, the target scale, and all 11
category vocabularies on eligible training rows only. It gives missing and
unseen categories separate IDs. It excludes zero or invalid end RTT labels.
Train and validation labels must arrive by their split cutoff. The test split
uses valid released labels.

Run these commands from the repository root:

```powershell
python -m MLP.prepare --dataset-dir student_dataset --output-dir data/full_mlp_16_24
python -m MLP.train --data-dir data/full_mlp_16_24 --output-dir data/MLP-16-24-mae-early-stop --loss mae --epochs 12 --seed 42
```

Preparation saves the source data, preprocessing state, and aligned feature
and target files in `data/full_mlp_16_24/`. Training uses CPU, batch size
4096, Adam at 0.001, MAE loss, no dropout, and no weight decay. It stops
after three consecutive epochs without a lower full-validation MAE. Use
`--patience 0` to turn off early stopping. It saves `last.pt` after each
epoch and `best.pt` when full-validation MAE improves. Training needs only
train and validation files; validation metrics are in
`data/MLP-16-24-mae-early-stop/results.json`. To evaluate the saved best
checkpoint on the test split explicitly, run:

```powershell
python -m MLP.train --data-dir data/full_mlp_16_24 --output-dir data/MLP-16-24-mae-early-stop --loss mae --evaluate-test
```

This opens the test files and writes `test_results.json`.

If training stops before it writes `results.json`, resume it with:

```powershell
python -m MLP.train --data-dir data/full_mlp_16_24 --output-dir data/MLP-16-24-mae-early-stop --loss mae --epochs 12 --seed 42 --resume
```

## Full run result

Preparation found 46,678,966 eligible train rows, 9,992,840 validation
rows, and 10,086,493 test rows. The run used seed 42. It stopped after
epoch 7 because epochs 5, 6, and 7 did not improve validation MAE.
Epoch 4 had the lowest full-validation MAE. The saved `best.pt` checkpoint
from that epoch scored the test split once. Errors use the source RTT units.

| Model | Validation MAE | Validation RMSE | Test MAE | Test RMSE |
| --- | ---: | ---: | ---: | ---: |
| MLP /16 and /24 | 1.818 | 25.003 | 4.021 | 228.504 |
| Zero change | 3.950 | 25.378 | 6.442 | 228.577 |
| Training median | 3.204 | 25.186 | 5.236 | 228.509 |

The training evaluation MAE fell after epoch 4 while validation MAE rose
from 1.818 to 1.832 by epoch 7. This pattern suggests overfitting.
Early stopping saved five epochs compared with the deleted 12-epoch run.
The selected epoch and all final metrics match that run. The test MAE is
close to the older six-prefix MAE model's 4.016, but it does not improve
on it. The older six-prefix weight-decay model reached 3.989 test MAE.
These models have different inputs and training settings.

![Training and validation MAE for the full run with early stopping](figures/mlp_early_stopping.png)

## Why we selected these prefixes

We tested seven IPv4/IPv6 prefix pairs on the same sample of 300,000
training flows and 92,413 validation flows. Each pair used one prefix for
the source and one for the destination. The model seed was 42. The trial
used MAE loss, Adam at 0.001, weight decay 0.0001, batch size 4096, and
12 epochs. We selected each pair's lowest validation MAE.

| IPv4 / IPv6 | Validation MAE |
| --- | ---: |
| /8 / /24 | 1.8111 |
| /16 / /24 | **1.7977** |
| /24 / /24 | 1.8150 |
| /16 / /32 | 1.8097 |
| /16 / /48 | 1.8065 |
| /24 / /48 | 1.8030 |
| /32 / /64 | 1.8278 |

IPv4 /16 and IPv6 /24 gave the lowest validation MAE in this sample test.
The test split was not used. The saved trial results are historical: they
were made before the current full-data layout changed.

![Training and validation MAE for seven prefix pairs](figures/prefix_ablation.png)

## Why the full run has no regularization

We used the same sample for six regularization settings. Each setting used
MAE loss, Adam at 0.001, batch size 4096, and 12 epochs. We used seeds
42, 43, and 44. The table shows the mean of the best validation MAE from
each seed.

| Setting | Three-seed mean validation MAE |
| --- | ---: |
| None | **1.8075** |
| Dropout 0.1 | 1.8197 |
| Dropout 0.3 | 1.8419 |
| Weight decay 0.0001 | 1.8102 |
| Weight decay 0.001 | 1.8213 |
| Dropout 0.1 and weight decay 0.0001 | 1.8190 |

No regularization gave the lowest mean validation MAE. Its lead over
weight decay 0.0001 was 0.0027 RTT units. The test split was not used.
These saved sample results are historical. We did not rerun them with the
current full-data preprocessing state.

![Three-seed mean training and validation MAE](figures/regularization_trials.png)
