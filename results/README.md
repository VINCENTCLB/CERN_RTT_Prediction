# ΔRTT experiment results

Use the **full test set** for the main performance table. The **validation pilot** below belongs in the preliminary experiments section. All errors use the original RTT target scale. Lower is better.

| Report section | Results | Scope |
| --- | --- | --- |
| Predictive performance | [Full-test status and submission notes](full-test/README.md) | 10,086,493 eligible test flows in the draft |
| Preliminary experiments | [14 Dec pilot](pilot-2026-12-14/README.md) · [LaTeX table](pilot-2026-12-14/table.tex) | 1,024 training and 256 validation flows |
| Earlier architecture and learning-rate experiments | [13 Dec archive](archive-2026-12-13/README.md) | Earlier sample and training code, before [PR #21](https://github.com/VINCENTCLB/CERN_RTT_Prediction/pull/21) |

## Validation pilot · 14 December 2026

On this sample, the supervised MLP had the lowest MAE for each of the three seeds. It also had the lowest mean RMSE. The masked autoencoder had lower mean MAE than T-JEPA, while T-JEPA had lower mean RMSE than the autoencoder.

| Model | Validation MAE | Validation RMSE |
| --- | ---: | ---: |
| MLP | **1.999 ± 0.023** | **5.929 ± 0.042** |
| Masked autoencoder | 2.191 ± 0.076 | 6.082 ± 0.040 |
| T-JEPA, 96 dimensions and 2 layers | 2.268 ± 0.057 | 5.978 ± 0.030 |

Values are means ± sample standard deviations over seeds 42, 43 and 44 on the same validation flows. Checkpoint selection also used this split. These estimates describe a small CPU experiment, so the full-test ranking remains open.

![Validation MAE and RMSE by model and seed](pilot-2026-12-14/comparison.png)

[Per-seed scores](pilot-2026-12-14/by_seed.csv) · [Summary CSV](pilot-2026-12-14/summary.csv) · [Settings and reproduction](pilot-2026-12-14/README.md)

## Adding results

For a new validation study, create a dated folder with the split, row counts, code revision, settings, seeds and aggregate metrics. Add a link above. Use [full-test](full-test/README.md) for held-out evaluations. Only share aggregate scores, figures and reproducibility notes here. Keep raw data, row-level predictions, model weights and machine-specific logs outside this public repository.
