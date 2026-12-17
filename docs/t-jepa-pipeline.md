# Network Flow RTT Prediction with JEPA — Architecture, Preprocessing & Execution Guide

This guide covers the **Firefly network flow $\Delta\text{RTT}$ prediction project using JEPA**: dataset structure and chronological splits, preprocessing and batching, JEPA learning mechanics and model architecture, phase-grouped hyperparameters, diagnostics, and full pipeline execution commands.

---

## 1. Dataset, Splits & Leakage Boundaries

The Firefly student flow dataset contains **67,244,519 reconstructed network flows** in `flows.parquet` spanning **2026-10-07T23:59:59.465736+00:00** to **2026-10-14T23:59:59.753340+00:00** (UTC), paired via `(flow_id, flow_start)` with target **`delta_rtt = end_rtt - start_rtt`** in source telemetry units.

* **Release files**
  * `flows.parquet`: Columnar Parquet file of 67,244,519 flows across 23 columns (identifiers/timestamps, RTTs, start-event endpoints/CRIC/application/host metadata, and diagnostic flags).
  * `splits.json`: Chronological UTC cutoffs targeting ~70% train (`train_end_inclusive = 2026-10-12T17:12:05.477960+00:00`, 47,071,163 rows), ~15% validation (`validation_end_inclusive = 2026-10-13T22:18:28.700870+00:00`, 10,086,678 rows), and ~15% test (strictly after the validation cutoff, 10,086,678 rows) while keeping equal-timestamp groups intact.
  * `manifest.json`: Records schema, version, creation time, validation results, and SHA-256 of `flows.parquet`.
* **Start-event inputs vs. forbidden leakage**
  * Allowed inputs: start-event metadata (`meta.src_ip`, `meta.dst_ip`, `meta.src_port`, `meta.dst_port`, `meta.protocol`, `meta.ip_version`, `meta.application`, `meta.experiment_name`, `meta.activity_id`, `meta.syslog.hostname`) and UTC time features from `flow_start` (`hour_utc`, `day_of_week_utc`), plus `start_rtt` once available. The current prepared feature set omits CRIC names and ASNs.
  * Forbidden inputs: `end_rtt`, `delta_rtt`, `flow_end`, derived flow duration, `endpoints_match`, `endpoints_reversed`, `start_fields_match`, and `flow_id` (identifier only).
* **Phase split usage**
  * Phase 1 (Pretraining): Uses training features and can monitor latent loss on validation features. The pretraining loop uses feature columns only.
  * Phase 2 (Downstream $\Delta\text{RTT}$ Probing / Fine-Tuning): Trains on `train` with `delta_rtt` targets and uses `validation` for tuning, overfitting checks, checkpoint selection, and early stopping.
  * Phase 3 (Final Evaluation): Loads the validation-selected checkpoint and reports validation scores and baselines. With `--evaluate-test`, it then scores the held-out split.

---

## 2. Preprocessing & Batching Pipelines

* **DuckDB & Parquet execution**: DuckDB runs vectorized, out-of-core SQL queries directly on `.parquet` files with `SET TimeZone='UTC'` and `TIMESTAMPTZ` casts so tens of millions of rows are filtered and aggregated without exhausting RAM.
* **`FeatureBuilder` (`processing/feature_builder.py`)**: Deduplicates IPs (`meta.src_ip`, `meta.dst_ip`) through `IpPrefixes().table(...)`, joins `src_prefix` and `dst_prefix` in DuckDB, extracts `hour_utc` and `day_of_week_utc`, assigns `split` from `splits.json`, and keeps `delta_rtt` and `start_rtt` without post-flow leakage columns.
* **`FullPreprocessor` (`processing/preprocessor.py`)**: Fits quartiles (`approx_quantile`) and distinct category vocabularies strictly on `WHERE split = 'train'`, reserves `0` for `<MISSING>` (`isna()`) and `1` for `<UNK>` (`category_sizes() = len(vocab) + 2`), transforms batches into `float32` numeric arrays (`(x - median) / scale`) and `int64` category arrays, stores `target_center` and `target_scale`, and persists state to `preprocessor.json`.
* **`prepare.py` (`FullDataPreparation`)**: Builds full eligible split caches (`source.parquet`, `preprocessor.json`, `preparation.json`, and `{split}_features.parquet` + `{split}_targets.parquet` for `train`, `validation`, and `test`).
* **`prepare_sample.py` (`prepare_sample`)**: Uses DuckDB hash pre-filtering, `splits.json` windows, and eligibility rules to create deterministic `train.parquet`, `validation.parquet`, and `sample.json` subsets (retaining raw IP and metadata columns) for fast debugging and prototyping.
* **`batch_JEPA.py` (`LabeledBatches`)**: Streams `{split}_features.parquet` (and optionally `{split}_targets.parquet` when `include_targets=True`) across row groups with optional shuffling, checking schemas, row counts, row-group counts, `row_id` alignment, finite values, and category bounds.

---

## 3. How JEPA Learning & Architecture Are Implemented

Tabular flow records are unordered columns rather than 2D image patches, so 2D vision stems (`PatchEmbed`, `ConvEmbed`) and 2D positional encodings are replaced with per-column flow tokenization and learnable column identities.

### Tokenization, Context/Target Masking & Predictor (`FlowVisionTransformer` + `NetFlowTPredictor`)
* **Per-column tokenization**: Categorical columns pass through per-column `nn.Embedding` tables and continuous/time columns pass through `nn.Linear` projections, stacked to `(B, num_tokens, embed_dim)` and summed with learnable `col_identity` embeddings `(1, num_tokens, embed_dim)`.
* **Disjoint context & target masks**: Each sample gets visible context column indices (`ctx_masks`) and masked target column indices (`tgt_masks`).
* **Predictor (`NetFlowTPredictor`)**: Projects encoder tokens into `predictor_embed_dim`, attaches positional/column embeddings for context and masked target positions, concatenates learnable `mask_token` queries for target positions, runs Transformer blocks (`Block`), applies `predictor_norm`, slices the predicted target tokens, and projects back to `embed_dim`.

### How `JEPA` Runs Each Phase
1. **Phase 1 — Self-supervised pretraining (`pretrain_step` + `update_target_encoder`)**:
   * Runs `target_encoder` (`copy.deepcopy(context_encoder)`, `requires_grad = False`, `eval()`) with `masks=None` under `torch.no_grad()` over all start-event tokens and gathers `z_tgt` at `tgt_masks`.
   * Runs `context_encoder` with gradients on `ctx_masks` to get `z_ctx`, predicts `z_pred = predictor(z_ctx, ctx_masks, tgt_masks)`, optionally LayerNorm-normalizes `z_pred` and `z_tgt`, computes `smooth_l1`, `mse`, or `l1` loss, updates `context_encoder` + `predictor` via optimizer, and updates `target_encoder` via EMA: $\bar{\theta} \leftarrow \tau\bar{\theta} + (1-\tau)\theta$ (with optional cosine annealing from `ema_tau` to `ema_tau_end`).
   * Each optimizer step updates the context encoder first. The target encoder then takes its exponential moving average of the updated weights.
   * The collapse metrics (`feat_std` and `effective_rank`) measure variation across the mean-pooled flow embeddings used for RTT prediction.
2. **Phase 2 — Downstream $\Delta\text{RTT}$ probing / fine-tuning (`encode_flow` + `finetune_step`)**:
   * Encodes all start-event tokens (`masks=None`) using `target_encoder` or `context_encoder` (`use_target_encoder`), mean-pools across tokens to `(B, embed_dim)`, and passes the representation through `rtt_head` (`LayerNorm -> Linear(embed_dim, head_hidden_dim) -> GELU -> Linear(head_hidden_dim, 1)`) against normalized `delta_rtt` (`(y - target_center) / target_scale`).
   * Supports either **frozen-encoder probing** (`freeze_encoder=True`, updating `rtt_head`) or **unfrozen fine-tuning** (`freeze_encoder=False`, updating both `rtt_head` and the selected encoder).
3. **Phase 3 — Inference & evaluation (`predict_delta_rtt` + `evaluate_split`)**:
   * Runs `predict_delta_rtt` in `.eval()` mode under `@torch.no_grad()`, unscales predictions back to source RTT units via `pred * target_scale + target_center`, and computes **MAE** and **RMSE** on `validation` and `test` alongside `zero_change` and `training_median` baselines.

---

## 4. Hyperparameters Grouped by Pipeline Phase

| Data & Cache | Architecture | Phase 1: Pretraining | Phase 2: Fine-Tuning / Probing | Phase 3 & Run Control |
| :--- | :--- | :--- | :--- | :--- |
| `prepared_dir` (`--prepared-dir`) | `encoder_variant` (`"tiny"`) | `pretrain_epochs` (`--pretrain-epochs`) | `finetune_epochs` (`--finetune-epochs`) | `patience` (`--patience`) |
| `dataset_dir` (`--dataset-dir`) | `encoder_depth` (`--encoder-depth`) | `pretrain_lr` (`--pretrain-lr`) | `head_lr` (`--head-lr`) | `max_eval_train_batches` |
| `use_sample_prep` (`--full-prep`) | `predictor_embed_dim` (`--predictor-embed-dim`) | `pretrain_weight_decay` (`--pretrain-weight-decay`) | `encoder_lr` (`--encoder-lr`) | `batch_size` (`--batch-size`) |
| `sample_train_rows` (`--sample-train-rows`) | `predictor_depth` (`--predictor-depth`) | `context_ratio` (`--context-ratio`) | `finetune_weight_decay` (`--finetune-weight-decay`) | `seed` (`--seed`) |
| `sample_val_rows` (`--sample-val-rows`) | `predictor_num_heads` (`--predictor-num-heads`) | `target_ratio` (`--target-ratio`) | `freeze_encoder` (`--unfreeze-encoder`) | `device` (`--device`) |
| `sample_hash_threshold` (`--sample-hash-threshold`) | `head_hidden_dim` (`--head-hidden-dim`) | `ema_tau` (`--ema-tau`) | `use_target_encoder` (`--use-context-encoder`) | `save_plots` |
| `encoder_builder` / `predictor_builder` | — | `ema_tau_end` (`--ema-tau-end`) | — | `mask_sampler` / `--resume` |
| — | — | `loss_type` (`smooth_l1`, `mse`, `l1`), `huber_beta`, `normalize_targets`, `log_collapse_every` | — | — |

* **Early stopping & diagnostics (`JepaPlotter`)**: Use early stopping primarily in Phase 2 (especially when unfreezing the encoder) while saving `best.pt` and `last.pt` separately; monitor Phase 1 collapse metrics (`feat_std`, `effective_rank`) rather than aggressively early-stopping pretraining, and never tune or stop on `test`. Plots written to `<output_dir>/plots/` are `phase1_pretraining.png`, `phase2_finetuning.png`, and `phase3_inference_baselines.png`.

On an interrupted run, repeat the original command with `--resume` and the same output directory.
The runner reuses the completed preparation. If a downstream epoch finished, `last.pt`
restores its model, optimizer, PyTorch RNG and validation history, including the early-stopping
counter derived from the best epoch. If training stopped before the first downstream checkpoint,
the runner restores the last complete epoch from `pretrain_last.pt` or starts
from the configured seed if no pretraining epoch finished. Older weights-only checkpoints can
still be used for scoring. Continuing training from them requires a new run.

---

## 5. Commands to Run the Full Pipeline

Run these commands from the repository root for an example T-JEPA run. Prepare
the cache once for each preprocessing setup. The standalone runner leaves the
prepared test files unopened by default. Use the [validation-only sweep](t-jepa-learning-rate-sweep.md)
to compare settings. Add `--evaluate-test` to a final run to open and score the
held-out split after selecting the best checkpoint on validation. The MeluXina
launcher enables test evaluation through `t_jepa.include_test` in [config/t-jepa.yaml](../config/t-jepa.yaml).

The standalone command defaults to batches of 1,024, two pretraining epochs,
and up to two probe epochs. The example below overrides those settings. The
reported four-seed run used batches of 1,024, three pretraining epochs, and up
to eight probe epochs. Use the [MeluXina launcher](../README.md#meluxina) for
the final settings.

```bash
# Step 1: Prepare full train, validation, and test Parquet files + preprocessor.json + preparation.json
python -m MLP.prepare --dataset-dir student_dataset --output-dir data/prepared_full

# Step 2: Run full JEPA workflow (Phase 1 pretraining -> Phase 2 fine-tuning/val -> Phase 3 test eval + plots)
python -m T_JEPA.run_JEPA --prepared-dir data/prepared_full --output-dir runs/jepa_full_run --full-prep --batch-size 4096 --seed 42 --patience 3 --encoder-depth 2 --predictor-embed-dim 48 --predictor-depth 2 --predictor-num-heads 4 --head-hidden-dim 128 --pretrain-epochs 5 --pretrain-lr 1e-3 --pretrain-weight-decay 0.0 --context-ratio 0.6 --target-ratio 0.4 --ema-tau 0.996 --ema-tau-end 0.999 --loss-type smooth_l1 --huber-beta 1.0 --finetune-epochs 8 --head-lr 1e-3 --encoder-lr 1e-4 --finetune-weight-decay 0.0
```
