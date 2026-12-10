# Full MLP baseline: IPv4 /16 and IPv6 /24

## Model and input data

Each flow has one source IP prefix and one destination IP prefix. The model
uses IPv4 /16 and IPv6 /24 for both addresses.

The model also uses eight numeric inputs:

- Signed-log start RTT.
- Sine and cosine of UTC hour.
- Sine and cosine of UTC weekday.
- Log source port and log destination port.
- A flag for missing start RTT.

Nine other categorical inputs describe CRIC names and ASNs for both ends,
application, experiment, activity, IP version, and reporting host.

Preparation learns the numeric scales, target scale, and 11 category
vocabularies from eligible training rows only. It gives different IDs to
missing and unseen category values. It excludes flows with zero or invalid end
RTT labels. Train and validation labels must arrive by their split cutoff.
The test split uses valid released labels.

## Prepare and train

Run these commands from the repository root, in this order:

```powershell
python -m MLP.prepare --dataset-dir student_dataset --output-dir data/full_mlp_16_24
python -m MLP.train --data-dir data/full_mlp_16_24 --output-dir data/MLP-16-24-mae-early-stop --loss mae --epochs 12 --seed 42
```

Preparation writes the source data, preprocessing state, and matched feature
and target files to `data/full_mlp_16_24/`.

Training uses CPU, a batch size of 4096, and Adam with a learning rate of
0.001. It uses MAE loss, no dropout, and no weight decay. After each epoch,
the runner saves `last.pt`. When validation MAE improves, it saves `best.pt`.
The runner stops after three epochs without an improvement in validation MAE.
Set `--patience 0` to turn off early stopping.

Training opens only the train and validation files. When training finishes,
the runner writes validation results to
`data/MLP-16-24-mae-early-stop/results.json`.

## Evaluate the test split

After training writes `results.json`, run this command to evaluate the saved
`best.pt` checkpoint:

```powershell
python -m MLP.train --data-dir data/full_mlp_16_24 --output-dir data/MLP-16-24-mae-early-stop --loss mae --evaluate-test
```

The runner loads `best.pt` before it opens the test files. It writes the test
results to `test_results.json`.

If training stops before it writes `results.json`, resume training with this
command. The runner restores the epoch history and PyTorch random state from
`last.pt`, even if `history.json` is incomplete.

```powershell
python -m MLP.train --data-dir data/full_mlp_16_24 --output-dir data/MLP-16-24-mae-early-stop --loss mae --epochs 12 --seed 42 --resume
```

## Results from an earlier full run

Preparation found 46,678,966 eligible train rows, 9,992,840 validation rows,
and 10,086,493 test rows. The run used seed 42. It stopped after epoch 7.
Validation MAE did not improve in epochs 5, 6, or 7. Epoch 4 had the lowest
validation MAE. The run used `best.pt` from epoch 4 to score the test split
once. The errors below use the source RTT units.

| Model | Validation MAE | Validation RMSE | Test MAE | Test RMSE |
| --- | ---: | ---: | ---: | ---: |
| MLP /16 and /24 | 1.818 | 25.003 | 4.021 | 228.504 |
| Zero change | 3.950 | 25.378 | 6.442 | 228.577 |
| Training median | 3.204 | 25.186 | 5.236 | 228.509 |

Training evaluation MAE fell after epoch 4. Validation MAE rose from 1.818 to
1.832 by epoch 7. This pattern suggests overfitting. Early stopping ended the
run five epochs before the planned 12 epochs.

This model had a test MAE of 4.021. An older six-prefix MAE model had 4.016.
An older six-prefix model with weight decay had 3.989. These runs used
different inputs and training settings, so the results are not directly
comparable.

![Training and validation MAE for the full run with early stopping](figures/mlp_early_stopping.png)

## Why we selected these prefixes

We tested seven IPv4/IPv6 prefix pairs on the same sample. The sample had
300,000 training flows and 92,413 validation flows. Each pair used one source
prefix and one destination prefix. Every trial used seed 42, MAE loss, and
Adam at 0.001. It also used weight decay 0.0001, batch size 4096, and 12
epochs. We selected the lowest validation MAE for each pair.

| IPv4 / IPv6 | Validation MAE |
| --- | ---: |
| /8 / /24 | 1.8111 |
| /16 / /24 | **1.7977** |
| /24 / /24 | 1.8150 |
| /16 / /32 | 1.8097 |
| /16 / /48 | 1.8065 |
| /24 / /48 | 1.8030 |
| /32 / /64 | 1.8278 |

IPv4 /16 and IPv6 /24 gave the lowest validation MAE in this sample test. We
did not use the test split to select the prefixes. These trial results come
from an earlier data layout.

![Training and validation MAE for seven prefix pairs](figures/prefix_ablation.png)

## Why the full run has no regularization

We tested six regularization settings on the same sample. Each setting used
MAE loss, Adam at 0.001, batch size 4096, and 12 epochs. We ran each setting
with seeds 42, 43, and 44. The table shows the mean of the best validation MAE
from those three runs.

| Setting | Three-seed mean validation MAE |
| --- | ---: |
| None | **1.8075** |
| Dropout 0.1 | 1.8197 |
| Dropout 0.3 | 1.8419 |
| Weight decay 0.0001 | 1.8102 |
| Weight decay 0.001 | 1.8213 |
| Dropout 0.1 and weight decay 0.0001 | 1.8190 |

No regularization gave the lowest mean validation MAE. Its lead over weight
decay 0.0001 was 0.0027 RTT units. We did not use the test split. These sample
results come from an earlier run. We did not repeat the trials with the
current full-data preprocessing state.

![Three-seed mean training and validation MAE](figures/regularization_trials.png)
