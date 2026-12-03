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
python -m MLP.train --data-dir data/full_mlp_16_24 --output-dir data/MLP-16-24-mae --loss mae --epochs 12 --seed 42
```

Preparation saves the source data, preprocessing state, and aligned feature
and target files in `data/full_mlp_16_24/`. Training uses CPU, batch size
4096, Adam at 0.001, MAE loss, no dropout, and no weight decay. It saves
`last.pt` after each epoch. It saves `best.pt` when full-validation MAE
improves. After the final epoch, it scores the test split with `best.pt`.
Validation and test metrics are in `data/MLP-16-24-mae/results.json`.

If training stops before it writes `results.json`, resume it with:

```powershell
python -m MLP.train --data-dir data/full_mlp_16_24 --output-dir data/MLP-16-24-mae --loss mae --epochs 12 --seed 42 --resume
```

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
