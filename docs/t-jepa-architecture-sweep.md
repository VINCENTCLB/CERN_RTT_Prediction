# T-JEPA encoder width and depth

This sweep extends the multi-seed runner in `T_JEPA.sweep` on main. Run it from the repository root using a single prepared cache. Each cell uses the same rows, seeds and pretraining learning rate. The two encoders have the same architecture. The context encoder learns during pretraining and the target encoder follows it by exponential moving average.

## Run the pilot

Set `data/paired` to the cache used by the other baselines. It must have `preprocessor.json`, `train_features.parquet`, `train_targets.parquet`, `validation_features.parquet` and `validation_targets.parquet`. Choose a new output directory. The sweep leaves any test files unopened.

Each feature and target pair must share the same `pair_id` and `split` in the Parquet metadata. If you have an earlier cache without these fields, regenerate it with the [current preparation pipeline](t-jepa-learning-rate-sweep.md#starting-from-raw-data). Reuse that one cache for all cells. The summary and plot reject missing or inconsistent validation pair IDs.

```bash
uv run --locked python -m T_JEPA.architecture_sweep \
  --prepared-dir data/paired --output-dir data/arch-pilot --device cpu \
  --dims 24 48 96 --depths 1 2 3 --pretrain-lr 0.001 \
  --seeds 42 43 44 45 46 47 48 49 50 51
uv run --locked python -m T_JEPA.plot_architecture data/arch-pilot
```

The command runs 90 fits. Omitting `--seeds` gives a 27-fit comparison with the earlier rate sweep using 42, 43 and 44. To check the setup on a GPU, start with `--device cuda --dims 48 --depths 1 --seeds 42 --pretrain-epochs 1 --finetune-epochs 1` and a fresh output directory. Check the GPU environment separately before scaling up.

- The default grid keeps 12 attention heads, so choose positive widths divisible by 12. Width also changes the per-head dimension and the input and output projections. The 96-wide, two-layer cell reproduces the tiny reference.
- The predictor stays at width 48 with two layers and four heads. Pretraining uses three epochs, batch size 128 and context/target ratios of 0.6/0.4.
- The downstream task uses the frozen target encoder with all input features and mean pooling. Only the regression head trains for up to eight epochs with learning rate 0.001 and patience three. The selected checkpoint minimizes validation MAE.
- Reusing the seeds controls the list of initializations. Exact masking sequences can vary with the model shape.

## Read the results

`runs.csv` has one row per seed and architecture. `summary.csv` ranks cells by mean validation MAE and reports MAE and RMSE in the original ΔRTT units, with sample standard deviations across seeds. A single seed has no standard deviation. The optional plot command creates `architecture.png`. The gold border marks the smallest mean in each panel. Checkpoints and training histories stay under `dim-*/lr-*/seed-*/`.

Both checkpoint selection and architecture comparison use the validation split. Treat the scores as exploratory. Reserve the test split for a final evaluation after selecting the configuration. Keep results from before the target-encoder update in PR #21 separate from new runs.

## Run the focused tests

```bash
uv run --locked python -m pytest -q tests/test_jepa_architecture.py
```
