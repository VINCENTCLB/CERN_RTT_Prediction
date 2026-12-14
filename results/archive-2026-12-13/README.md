# Archived validation experiments · 13 December 2026

**Historical pilot.** These runs predate [PR #21](https://github.com/VINCENTCLB/CERN_RTT_Prediction/pull/21), which changed when the target encoder updates. They also used a different prepared sample from the [14 December pilot](../pilot-2026-12-14/README.md). Both samples had 1,024 training and 256 validation flows. The earlier cache lacks the file-pair IDs used by the current pipeline. Keep each study separate.

## Baselines and pretraining learning rates

[Five-setting summary](rates_and_baselines_summary.csv) · [15 seed-level scores](rates_and_baselines.csv) · [Plot](rates_and_baselines.png)

The MLP, masked autoencoder and three T-JEPA learning rates used seeds 42–44. The MLP has an empty pretraining rate because it trains directly on the prediction task. T-JEPA used embedding dimension 96 and two encoder layers. The masked autoencoder used width 32, one layer, four heads and 30% masking. The supervised stages ran for up to eight epochs with batch size 128 and patience three.

## T-JEPA width and depth

[Nine-setting summary](architecture_summary.csv) · [90 seed-level scores](architecture_by_seed.csv) · [Heatmaps](architecture.png) · [Seed variation](seeds.png)

We crossed widths 24, 48 and 96 with depths 1, 2 and 3. Each setting used seeds 42–51. The predictor stayed at width 48 with two layers and four heads. The model used 12 encoder attention heads, three epochs of pretraining at 0.001 and a frozen target encoder for the downstream task.

The 96-wide, one-layer model had the lowest mean validation MAE (1.8213). The 48-wide, one-layer model had the lowest mean validation RMSE (2.6688). These configurations are candidates for further evaluation.

The 96-wide, two-layer setting at 0.001 appears in both studies for seeds 42–44. Count those three combinations once if combining records. All reported scores use validation data.

![Earlier T-JEPA validation scores by width and depth](architecture.png)

[Back to all results](../README.md)
