# Predicting delta RTT with a frozen encoder

Start with the [pretraining setup](autoencoder-pretraining.md). For each train or validation
split, provide matching `*_features.parquet` and `*_targets.parquet` files plus
the same training-fitted `preprocessor.json`. The model mean-pools the unmasked
encoder outputs and fits a regression head to the scaled delta RTT with L1 loss.
The best probe is selected using validation MAE in the original RTT units.
Patience in `configs/ae_probe.yaml` counts consecutive epochs without improvement.

## One job per seed

Use one fresh output directory per job. The first command runs pretraining and
probing together. The second is the alternative when a pretrained checkpoint already exists.

~~~sh
uv run --locked python -m autoencoder.experiment --data-dir data/full_mlp_16_24 --output-dir data/ae-job-42 --seed 42 --device cpu
uv run --locked python -m autoencoder.probe train --data-dir data/full_mlp_16_24 --pretrained data/ae-pretrain-42/best.pt --output-dir data/ae-head-42 --config configs/ae_probe.yaml --seed 42
~~~

Each joint run saves both checkpoints, settings and validation metrics under
the seed directory. For a GPU job use `--device cuda`. For a local pilot or small
Optuna search, use the following commands.

~~~sh
uv run --locked python -m autoencoder.experiment --data-dir data/full_mlp_16_24 --output-dir data/ae-pilot --seeds pilot
uv run --locked python -m autoencoder.experiment --data-dir data/full_mlp_16_24 --output-dir data/ae-search --seed 42 --trials 4
~~~

The search uses validation RTT MAE, varying encoder embedding dimension and
sharing the sampled learning rate, hidden width and weight decay between the two
stages. Reuse the selected settings with `--encoder data/ae-search/best_pretrain.yaml`
and `--probe data/ae-search/best_probe.yaml`. The pilot and final seed lists in
`configs/ae_comparison.yaml` are proposals to align with other models. Launch
one job per seed on the cluster. A local `--seeds final` loop trains and selects
four models using training and validation files.

## Evaluate a checkpoint later

For the example below, supply the identical fitted metadata and the two test
Parquet files in the later directory. Reserve this command for final evaluation.

~~~sh
uv run --locked python -m autoencoder.probe evaluate --data-dir data/later --checkpoint data/ae-job-42/42/probe/best.pt --split test --output data/test-42.json
~~~

## Compare models

Give each model a JSON array with one object per seed, using the format of
`results.json` from the joint run. Required fields are `seed`, `mae`, `rmse`,
`split`, `rows`, `preprocessor_hash` and `pair_id`. For separate jobs, combine their
result objects into one array per model. Score every checkpoint on the same
prepared files. The MLP and single-run T-JEPA reports record the identifier as
`validation_pair_id` or `test_pair_id`. Use the corresponding value for `pair_id`.
The comparison rejects different preparations even when their row counts and
preprocessing match. Re-evaluate older reports that lack the identifier.

~~~sh
uv run --locked python -m autoencoder.compare data/ae-pilot/results.json data/mlp-validation.json --seeds pilot
~~~

The report gives MAE and RMSE averaged across seeds, each paired MAE difference
(candidate minus reference), its mean and sample standard deviation. Positive
differences favor the reference. Use `--seeds final` for four matched evaluations.
