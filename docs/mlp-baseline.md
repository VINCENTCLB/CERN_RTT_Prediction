# MLP baseline

## Model and input data

Each flow has a source IP prefix and a destination IP prefix. The model uses
IPv4 /16 and IPv6 /24 for both addresses.

The model also uses eight numeric inputs:

- Signed-log start RTT.
- Sine and cosine of UTC hour.
- Sine and cosine of UTC weekday.
- Log source port and log destination port.
- A flag for missing start RTT.

Five more categorical inputs describe application, experiment, activity,
IP version, and reporting host.

Preparation fits the numeric scales, target scale, and seven category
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
Prepare the data again if its files were made before pair IDs were added. The
reader requires matching pair IDs in each feature and target file.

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
from the checkpoint with the latest saved epoch.
It then runs the remaining trials. Use one tuning process per output directory.
Keep the data, configs, seed, and device the same.
When the study finishes, it writes `best_config.yaml` and `summary.json`.
It does not open the test files. Use `best_config.yaml` with `MLP.train` for
each final seed, in a new output directory for each run.

## Resume a run

If training stops before it writes `results.json`, use the same config and
seed to resume it:

```powershell
uv run --locked python -m MLP.train --config configs/mlp.yaml --seed 42 --device cpu --data-dir data/full_mlp_16_24 --output-dir data/MLP-16-24-mae-early-stop --resume
```

The program restores the model, optimizer, epoch history, and PyTorch random
state from the checkpoint with the latest saved epoch. This can be `best.pt`
when `last.pt` is missing or older. It can restore the history even if
`history.json` is incomplete. Use the original seed and batch size. Resume
rejects different values. Resume on the same device for consistent behavior.

Older checkpoints that do not record the seed and batch size cannot resume.
Start a new run in a new output directory.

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

## Run the sample experiments

Use the preprocessor saved by the full preparation command above.

```sh
uv run --locked python -m MLP.prepare_sample --dataset-dir student_dataset --output-dir data/MLP-sample
uv run --locked python -m MLP.experiments.prefix_ablation --sample-dir data/MLP-sample --preprocessor-dir data/full_mlp_16_24 --output-dir data/MLP-sample/new_prefix_ablation
uv run --locked python -m MLP.experiments.regularization --sample-dir data/MLP-sample --preprocessor-dir data/full_mlp_16_24 --output-dir data/MLP-sample/new_regularization
```

## Why we selected these prefixes (FROM OLD PREPROCESSING)

We tested seven IPv4/IPv6 prefix pairs on the same sample. The sample had
300,000 training flows and 92,413 validation flows. Each pair used one source
prefix and one destination prefix. Every trial used seed 42, MAE loss, and
Adam at 0.001. It also used weight decay 0.0001, batch size 4096, and 12
epochs. We selected the lowest validation MAE for each pair.


| IPv4 / IPv6 | Validation MAE |
| ----------- | -------------: |
| /8 / /24    |         1.8111 |
| /16 / /24   |     **1.7977** |
| /24 / /24   |         1.8150 |
| /16 / /32   |         1.8097 |
| /16 / /48   |         1.8065 |
| /24 / /48   |         1.8030 |
| /32 / /64   |         1.8278 |

IPv4 /16 and IPv6 /24 gave the lowest validation MAE in this sample test. We
did not use the test split to select the prefixes. These trial results come
from an earlier data layout.

![Training and validation MAE for seven prefix pairs](figures/prefix_ablation.png)
