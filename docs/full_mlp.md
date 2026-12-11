# Full MLP baseline: IPv4 /16 and IPv6 /24

## Model and input data

Each flow has a source IP prefix and a destination IP prefix. The model uses
IPv4 /16 and IPv6 /24 for both addresses.

The model also uses eight numeric inputs:

- Signed-log start RTT.
- Sine and cosine of UTC hour.
- Sine and cosine of UTC weekday.
- Log source port and log destination port.
- A flag for missing start RTT.

Nine more categorical inputs describe CRIC names and ASNs for both ends,
application, experiment, activity, IP version, and reporting host.

Preparation fits the numeric scales, target scale, and 11 category
vocabularies on eligible training rows. It gives different IDs to missing and
unseen category values. It excludes flows with zero or invalid end RTT labels.
Train and validation labels must be available by their split cutoff. The test
split uses valid released labels.

## Prepare and train

Run these commands from the repository root. `uv run --locked` uses the
versions in `uv.lock`.

```powershell
uv run --locked python -m MLP.prepare --dataset-dir student_dataset --output-dir data/full_mlp_16_24
uv run --locked python -m MLP.train --config configs/mlp.yaml --seed 42 --device cpu --data-dir data/full_mlp_16_24 --output-dir data/MLP-16-24-mae-early-stop
```

Preparation writes the source data, preprocessing state, and matched feature
and target files to `data/full_mlp_16_24/`.

Set the model size, learning rate, loss, batch size, number of epochs, and
patience in `configs/mlp.yaml`. The supplied config uses MAE loss, a batch
size of 4096, and Adam with a learning rate of 0.001. It uses no dropout or
weight decay. Set `patience: 0` to turn off early stopping.

Set one seed with `--seed`. Use `--device cpu`, or use `--device cuda` on a
machine with a CUDA GPU and a CUDA-enabled PyTorch build. One command trains
one model with one config and one seed. Start a separate job for each run.

Training reads the prepared train and validation splits. It does not open the
test files, so it can run when they are absent. After each epoch, it saves
`last.pt`. It saves `best.pt` when validation mean absolute error (MAE)
improves. With the supplied config, training stops after three epochs without
an improvement.
When training ends, it writes `results.json` with the validation results.

To graph a completed run, use its output directory:

```powershell
uv run --locked python -m MLP.plot --run-dir data/MLP-16-24-mae-early-stop
```

This command writes `training_plot.png` in that directory. The left graph
shows training batch MAE, grouped into at most 500 points for a long run. The
right graph shows training sample MAE and validation MAE by epoch. The orange
line marks the epoch saved in `best.pt`. The heading gives the final validation
MAE and RMSE. The training sample uses at most 128 batches per epoch. The
plot command does not open test data.

## Tune the MLP

Use one seed for all trials. The search file lists the candidate settings
and the total number of completed trials. For a full-data study, run:

```powershell
uv run --locked python -m MLP.tune --config configs/mlp.yaml --search-config configs/mlp_search.yaml --seed 42 --device cuda --data-dir data/full_mlp_16_24 --output-dir data/MLP-tuning-full
```

The tuning script runs one trial at a time and selects the lowest validation
MAE. Each trial directory contains its config, checkpoint, and score. The
study saves its state in `study.log`. If a full-data run stops, repeat the
same command with the same output directory. It resumes an unfinished trial
from `last.pt`, then runs the remaining trials. If `last.pt` does not exist yet,
it restarts that trial and keeps any partial `best.pt` as a backup. Use one
tuning process per output directory. Keep the data, configs, seed, and device
the same.
When the study finishes, it writes `best_config.yaml` and `summary.json`.
It does not open the test files. Use `best_config.yaml` with `MLP.train` for
each final seed, in a new output directory for each run.

For a small workflow check, use the saved preprocessing state to prepare the
same sampled flows for both the sample experiments and MLP training:

```powershell
uv run --locked python -m MLP.prepare_sample --dataset-dir student_dataset --output-dir data/MLP-sample-pilot --train-rows 20000 --validation-rows 5000 --preprocessor-dir data/full_mlp_16_24
uv run --locked python -m MLP.tune --config configs/mlp_pilot.yaml --search-config configs/mlp_search_pilot.yaml --seed 42 --device cpu --data-dir data/MLP-sample-pilot/prepared --output-dir data/MLP-sample-pilot-tuning
```

The raw `train.parquet` and `validation.parquet` files remain available for
the prefix and regularization experiments. The `prepared/` directory has
matched feature and target files for `MLP.train` and `MLP.tune`. It has no
test files. Use the full prepared data for the final tuning and training runs.

## Resume a run

If training stops before it writes `results.json`, use the same config and
seed to resume it:

```powershell
uv run --locked python -m MLP.train --config configs/mlp.yaml --seed 42 --device cpu --data-dir data/full_mlp_16_24 --output-dir data/MLP-16-24-mae-early-stop --resume
```

The program restores the model, optimizer, epoch history, and PyTorch random
state from `last.pt`. It can restore the history even if `history.json` is
incomplete. Resume on the same device for consistent behavior.

## Evaluate the test split

Wait until training writes `results.json`. Then put the prepared test files in
the data directory and run:

```powershell
uv run --locked python -m MLP.train --config configs/mlp.yaml --seed 42 --device cpu --data-dir data/full_mlp_16_24 --output-dir data/MLP-16-24-mae-early-stop --evaluate-test
```

The program loads `best.pt` before it opens the test files. It writes the
test scores to `test_results.json`. Use the same config and seed as training.

## Check the code

Install the Git hook once:

```powershell
uv run --locked pre-commit install
```

The hook runs `ruff check` and `ruff format` on Python files before each
commit.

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
