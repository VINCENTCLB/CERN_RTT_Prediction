"""Modular execution pipeline for JEPA pretraining, delta_rtt fine-tuning, and evaluation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable
from architecture.model import (
    ftransformer_base,
    ftransformer_large,
    ftransformer_small,
    ftransformer_tiny,
    netflow_predictor,
)
from MLP.prepare import FullDataPreparation
from MLP.prepare_sample import prepare_sample
from processing.preprocessor import FullPreprocessor, parse_flow_starts
from processing.training import FrozenBatches, progress, restore_pretraining, save_pretraining
from T_JEPA.batch_JEPA import LabeledBatches, new_pair_metadata
from T_JEPA.JEPA import JEPA
from T_JEPA.plotting import JepaPlotter


REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


MaskSamplerFn = Callable[[int, int, torch.device], tuple[torch.Tensor, torch.Tensor]]


def default_disjoint_mask_sampler(
    num_ctx: int, num_tgt: int
) -> MaskSamplerFn:
    """Create a per-sample disjoint column mask sampler for (B, num_tokens)."""

    def _sample(batch_size: int, num_tokens: int, device: torch.device):
        if num_ctx < 1 or num_tgt < 1 or num_ctx + num_tgt > num_tokens:
            raise ValueError(
                f"Invalid mask counts num_ctx={num_ctx}, num_tgt={num_tgt} for num_tokens={num_tokens}"
            )
        # Independent random permutations, with no Python loop over flows.
        perm = torch.rand(batch_size, num_tokens, device=device).argsort(dim=1)
        ctx_masks = perm[:, :num_ctx].sort(dim=1).values
        tgt_masks = perm[:, num_ctx:num_ctx + num_tgt].sort(dim=1).values
        return ctx_masks, tgt_masks

    return _sample

@dataclass
class JepaExperimentConfig:
    """All tunable hyperparameters and paths for a modular JEPA experiment."""

    output_dir: Path

    # Data sources: either supply an existing `prepared_dir` with {split}_features.parquet &
    # {split}_targets.parquet, or supply `dataset_dir` to prepare sample/full data into `prepared_dir`.
    prepared_dir: Path | None = None
    dataset_dir: Path | None = None
    use_sample_prep: bool = True
    sample_train_rows: int = 2000
    sample_val_rows: int = 500
    sample_hash_threshold: int = 100

    # Batching & general training
    batch_size: int = 1024
    seed: int = 42
    patience: int = 3
    max_eval_train_batches: int | None = 128
    device: str = "auto"
    save_plots: bool = True

    # Encoder & predictor architecture hyperparameters
    encoder_variant: str = "tiny"
    encoder_depth: int = 2
    predictor_embed_dim: int = 48
    predictor_depth: int = 2
    predictor_num_heads: int = 4
    head_hidden_dim: int = 128

    # Phase 1: JEPA pretraining hyperparameters
    pretrain_epochs: int = 2
    pretrain_lr: float = 1e-3
    pretrain_weight_decay: float = 0.0
    context_ratio: float = 0.6
    target_ratio: float = 0.4
    ema_tau: float = 0.996
    ema_tau_end: float | None = 0.999
    loss_type: str = "smooth_l1"
    huber_beta: float = 1.0
    normalize_targets: bool = True
    log_collapse_every: int = 10

    # Phase 2: Downstream delta_rtt fine-tuning / probing hyperparameters
    finetune_epochs: int = 2
    head_lr: float = 1e-3
    encoder_lr: float = 1e-4
    finetune_weight_decay: float = 0.0
    freeze_encoder: bool = True
    use_target_encoder: bool = True
    cache_embeddings: bool = False

    # Optional custom callables for advanced experimentation
    encoder_builder: Callable[[list[int], int], torch.nn.Module] | None = field(
        default=None, repr=False
    )
    predictor_builder: Callable[[int, int], torch.nn.Module] | None = field(
        default=None, repr=False
    )
    mask_sampler: MaskSamplerFn | None = field(default=None, repr=False)

    # Sweeps use validation for selection and leave the test files unopened.
    include_test: bool = True


class JepaPipelineRunner:
    """Encapsulates data preparation, Phase 1 pretraining, Phase 2 fine-tuning, and evaluation."""

    def __init__(self, config: JepaExperimentConfig):
        self.config = config
        self.output_dir = Path(config.output_dir).expanduser().resolve()
        self.device = self._resolve_device(config.device)
        self.preprocessor: FullPreprocessor | None = None
        self.preprocessor_hash: str | None = None
        self.model: JEPA | None = None
        self.loaders: dict[str, LabeledBatches] = {}
        self.frozen: dict[str, FrozenBatches] = {}
        self.plotter = JepaPlotter(self.output_dir / "plots") if config.save_plots else None

    @staticmethod
    def _resolve_device(device_pref: str) -> torch.device:
        if device_pref == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device_pref)

    @staticmethod
    def _write_split_parquet(
        frame: pd.DataFrame,
        preprocessor: FullPreprocessor,
        out_dir: Path,
        split: str,
        include_targets: bool = True,
    ) -> int:
        numbers, categories = preprocessor.transform(frame)
        numbers = np.asarray(numbers, dtype=np.float32)
        categories = np.asarray(categories, dtype=np.int64)
        n_rows = len(frame)
        row_ids = pa.array(np.arange(n_rows, dtype=np.int64))

        metadata = new_pair_metadata(split)
        feat_schema = pa.schema([
            ("row_id", pa.int64()),
            ("x_num", pa.list_(pa.float32(), numbers.shape[1])),
            ("x_cat", pa.list_(pa.int64(), categories.shape[1])),
        ], metadata=metadata)
        with pq.ParquetWriter(out_dir / f"{split}_features.parquet", feat_schema) as writer:
            writer.write_table(
                pa.table({
                    "row_id": row_ids,
                    "x_num": pa.FixedSizeListArray.from_arrays(
                        pa.array(numbers.reshape(-1), type=pa.float32()), numbers.shape[1]
                    ),
                    "x_cat": pa.FixedSizeListArray.from_arrays(
                        pa.array(categories.reshape(-1), type=pa.int64()), categories.shape[1]
                    ),
                })
            )

        if include_targets and "delta_rtt" in frame.columns:
            tgt_schema = pa.schema([("row_id", pa.int64()), ("y", pa.float64())], metadata=metadata)
            with pq.ParquetWriter(out_dir / f"{split}_targets.parquet", tgt_schema) as writer:
                writer.write_table(
                    pa.table({
                        "row_id": row_ids,
                        "y": pa.array(
                            frame["delta_rtt"].to_numpy(dtype=np.float64), type=pa.float64()
                        ),
                    })
                )
        return n_rows

    @staticmethod
    def _build_sample_features(sample_df: pd.DataFrame, split: str, dataset_dir: Path) -> pd.DataFrame:
        """Build derived features strictly on sampled rows matching full-data feature rules."""
        from processing.ip_addresses import IpPrefixes

        df = sample_df.copy()
        df["split"] = split

        start_ts = parse_flow_starts(df["flow_start"])
        df["hour_utc"] = start_ts.dt.hour.astype(np.int64)
        # pandas dayofweek: Mon=0..Sun=6 -> DuckDB dow: Sun=0, Mon=1, ..., Thu=4, Sat=6
        df["day_of_week_utc"] = ((start_ts.dt.dayofweek + 1) % 7).astype(np.int64)

        if "meta.protocol" not in df.columns:
            df["meta.protocol"] = "unknown"

        ip_cols = [col for col in ("meta.src_ip", "meta.dst_ip") if col in df.columns]
        unique_ips = sorted({
            str(ip)
            for col in ip_cols
            for ip in df[col].dropna().tolist()
        })
        prefix_lookup: dict[str, str] = {}
        if unique_ips:
            prefix_df = IpPrefixes().table(unique_ips)
            prefix_lookup = dict(zip(prefix_df["ip"], prefix_df["prefix"]))

        for side, col in (("src", "meta.src_ip"), ("dst", "meta.dst_ip")):
            if col in df.columns:
                df[f"{side}_prefix"] = df[col].map(prefix_lookup)
            elif f"{side}_prefix" not in df.columns:
                df[f"{side}_prefix"] = None

        return df
    def prepare_cache(self) -> Path:
        """Use an existing prepared cache or build one from dataset_dir."""
        cfg = self.config
        if cfg.prepared_dir is not None:
            prep_dir = Path(cfg.prepared_dir).expanduser().resolve()
            has_train = (prep_dir / "train_features.parquet").exists() and (
                prep_dir / "preprocessor.json"
            ).exists()
            if has_train:
                return prep_dir
        else:
            prep_dir = self.output_dir / "prepared_cache"

        if cfg.dataset_dir is None:
            raise ValueError(
                "Provide `prepared_dir` with existing features/preprocessor or `dataset_dir` to prepare data."
            )

        dataset_dir = Path(cfg.dataset_dir).expanduser().resolve()
        if prep_dir.exists() and any(prep_dir.iterdir()):
            raise ValueError(f"Cache directory is not empty: {prep_dir}")
        prep_dir.mkdir(parents=True, exist_ok=True)

        if not cfg.use_sample_prep:
            FullDataPreparation(dataset_dir, prep_dir).run()
            return prep_dir

        raw_sample_dir = self.output_dir / "raw_sample"
        if raw_sample_dir.exists() and any(raw_sample_dir.iterdir()):
            raise ValueError(f"Sample directory is not empty: {raw_sample_dir}")
        prepare_sample(
            dataset_dir=dataset_dir,
            output_dir=raw_sample_dir,
            train_rows=cfg.sample_train_rows,
            validation_rows=cfg.sample_val_rows,
            threshold=cfg.sample_hash_threshold,
            seed=cfg.seed,
        )

        train_raw = pq.read_table(raw_sample_dir / "train.parquet").to_pandas()
        val_raw = pq.read_table(raw_sample_dir / "validation.parquet").to_pandas()

        train_feat_df = self._build_sample_features(train_raw, "train", dataset_dir)
        val_feat_df = self._build_sample_features(val_raw, "validation", dataset_dir)
        sampled_df = pd.concat([train_feat_df, val_feat_df], ignore_index=True)

        source_path = prep_dir / "source.parquet"
        pq.write_table(pa.Table.from_pandas(sampled_df, preserve_index=False), source_path)

        preprocessor = FullPreprocessor()
        preprocessor.fit(source_path)
        preprocessor.save(prep_dir / "preprocessor.json")

        counts = {}
        for split, split_frame in (("train", train_feat_df), ("validation", val_feat_df)):
            counts[split] = self._write_split_parquet(
                split_frame.reset_index(drop=True),
                preprocessor,
                prep_dir,
                split,
                include_targets=True,
            )

        (prep_dir / "preparation.json").write_text(
            json.dumps(
                {
                    "counts": counts,
                    "numeric_columns": preprocessor.numeric_columns,
                    "category_columns": preprocessor.category_columns,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return prep_dir

    def _open_loaders(self, prep_dir: Path) -> None:
        assert self.preprocessor is not None
        num_features = len(self.preprocessor.numeric_columns)
        category_sizes = self.preprocessor.category_sizes()
        meta_path = prep_dir / "preparation.json"
        expected_counts = (
            json.loads(meta_path.read_text(encoding="utf-8")).get("counts", {})
            if meta_path.exists()
            else {}
        )

        self.close()
        splits = ("train", "validation")
        if self.config.include_test:
            splits += ("test",)
        for split in splits:
            feat_file = prep_dir / f"{split}_features.parquet"
            tgt_file = prep_dir / f"{split}_targets.parquet"
            if not feat_file.exists():
                continue
            has_targets = tgt_file.exists()
            loader = LabeledBatches(
                prep_dir, split, num_features, category_sizes, include_targets=has_targets
            )
            if split in expected_counts and loader.count != expected_counts[split]:
                loader.close()
                raise ValueError(f"Prepared {split} count does not match metadata")
            if loader.count == 0 and (split == "validation" or has_targets):
                loader.close()
                raise ValueError(f"{split.capitalize()} split must contain at least one row.")
            self.loaders[split] = loader

    def close(self) -> None:
        """Close all open Parquet batch readers."""
        for loader in self.loaders.values():
            loader.close()
        self.loaders.clear()
        self.frozen.clear()

    def build_model(self, total_pretrain_steps: int) -> JEPA:
        """Instantiate context encoder, predictor, and JEPA wrapper from config."""
        assert self.preprocessor is not None
        cfg = self.config
        cat_cardinalities = self.preprocessor.category_sizes()
        num_continuous = len(self.preprocessor.numeric_columns)

        if cfg.encoder_builder is not None:
            context_encoder = cfg.encoder_builder(cat_cardinalities, num_continuous)
        else:
            if cfg.encoder_variant == "tiny":
                context_encoder = ftransformer_tiny(
                    cat_cardinalities=cat_cardinalities,
                    num_continuous=num_continuous,
                    depth=cfg.encoder_depth,
                    seed=cfg.seed,
                )
            elif cfg.encoder_variant == "small":
                context_encoder = ftransformer_small(
                    cat_cardinalities=cat_cardinalities,
                    num_continuous=num_continuous,
                    depth=cfg.encoder_depth,
                    seed=cfg.seed,
                )
            elif cfg.encoder_variant == "base":
                context_encoder = ftransformer_base(
                    cat_cardinalities=cat_cardinalities,
                    num_continuous=num_continuous,
                    depth=cfg.encoder_depth,
                    seed=cfg.seed,
                )
            elif cfg.encoder_variant == "large":
                context_encoder = ftransformer_large(
                    cat_cardinalities=cat_cardinalities,
                    num_continuous=num_continuous,
                    depth=cfg.encoder_depth,
                    seed=cfg.seed,
                )
            else:
                raise ValueError(f"Unknown encoder_variant: {cfg.encoder_variant}. please choose a valid variant from 'tiny', 'small', 'base', or 'large'.")

        if cfg.predictor_builder is not None:
            predictor = cfg.predictor_builder(
                context_encoder.num_tokens, context_encoder.embed_dim
            )
        else:
            predictor = netflow_predictor(
                num_tokens=context_encoder.num_tokens,
                embed_dim=context_encoder.embed_dim,
                predictor_embed_dim=cfg.predictor_embed_dim,
                depth=cfg.predictor_depth,
                num_heads=cfg.predictor_num_heads,
                seed=cfg.seed +1,
            )

        if not hasattr(predictor, "num_tokens"):
            predictor.num_tokens = context_encoder.num_tokens
        if not hasattr(predictor, "embed_dim"):
            predictor.embed_dim = context_encoder.embed_dim

        model = JEPA(
            context_encoder=context_encoder,
            predictor=predictor,
            ema_tau=cfg.ema_tau,
            ema_tau_end=cfg.ema_tau_end,
            total_steps=max(1, total_pretrain_steps),
            loss_type=cfg.loss_type,
            huber_beta=cfg.huber_beta,
            normalize_targets=cfg.normalize_targets,
            head_hidden_dim=cfg.head_hidden_dim,
            seed=cfg.seed + 2,
        ).to(self.device)
        return model

    def _get_mask_sampler(self, num_tokens: int) -> MaskSamplerFn:
        if self.config.mask_sampler is not None:
            return self.config.mask_sampler
        num_ctx = max(1, int(self.config.context_ratio * num_tokens))
        num_tgt = max(1, min(num_tokens - num_ctx, int(round(self.config.target_ratio * num_tokens))))
        if num_ctx + num_tgt > num_tokens:
            num_tgt = max(1, num_tokens - num_ctx)
        return default_disjoint_mask_sampler(num_ctx=num_ctx, num_tgt=num_tgt)

    def _unscale_predictions(self, scaled_preds: np.ndarray) -> np.ndarray:
        assert self.preprocessor is not None
        center = getattr(self.preprocessor, "target_center", 0.0)
        scale = getattr(self.preprocessor, "target_scale", 1.0)
        return scaled_preds * scale + center

    def _scale_targets(self, raw_targets: np.ndarray) -> np.ndarray:
        assert self.preprocessor is not None
        center = getattr(self.preprocessor, "target_center", 0.0)
        scale = getattr(self.preprocessor, "target_scale", 1.0)
        safe_scale = scale if scale != 0 else 1.0
        return (raw_targets - center) / safe_scale

    def _validate_output_dir(self, resume: bool) -> None:
        """Fail fast before creating/modifying run artifacts if an incompatible run exists."""
        if not self.output_dir.exists():
            return

        results_path = self.output_dir / "results.json"
        last_path = self.output_dir / "last.pt"
        best_path = self.output_dir / "best.pt"

        if results_path.exists():
            raise ValueError("Run already has results.json; choose a new output directory")

        if not resume:
            existing_artifacts = [
                p for p in (
                    last_path,
                    best_path,
                    self.output_dir / "pretrain_history.json",
                    self.output_dir / "pretrain_last.pt",
                    self.output_dir / "history.json",
                )
                if p.exists()
            ] + sorted(self.output_dir.glob("*_batches_epoch_*.csv"))

            if existing_artifacts:
                raise ValueError(
                    f"Output directory '{self.output_dir}' already contains run artifacts; "
                    "choose a new output directory or pass resume=True"
                )

    def pretrain(self, log_dir: Path) -> list[dict]:
        """Phase 1: Self-supervised masked latent pretraining on train split."""
        assert self.model is not None
        cfg = self.config
        train_loader = self.loaders["train"]
        sampler = self._get_mask_sampler(self.model.num_tokens)

        optimizer = torch.optim.AdamW(
            list(self.model.context_encoder.parameters()) + list(self.model.predictor.parameters()),
            lr=cfg.pretrain_lr,
            weight_decay=cfg.pretrain_weight_decay,
        )

        last = log_dir / "pretrain_last.pt"
        settings = {
            "config": self._checkpoint_config(), "device": self.device.type,
            "preprocessor_hash": self.preprocessor_hash,
            "pair_ids": [
                (self.loaders[s].features.metadata.metadata or {}).get(b"pair_id")
                for s in ("train", "validation") if s in self.loaders
            ],
        }
        metrics_history = (
            restore_pretraining(last, self.model, optimizer, settings) if last.is_file() else []
        )
        steps = train_loader.batch_count(cfg.batch_size)
        global_step = len(metrics_history) * steps
        # Only the last sampled diagnostic was ever kept in the epoch summary.
        interval = cfg.log_collapse_every
        diagnostic_step = steps - steps % interval if interval > 0 else 0
        for epoch in range(len(metrics_history), cfg.pretrain_epochs):
            self.model.context_encoder.train()
            self.model.predictor.train()
            batch_csv = log_dir / f"pretrain_batches_epoch_{epoch + 1}.csv"
            total_loss = 0.0
            total_rows = 0
            last_collapse: dict[str, float] | None = None
            last_tau = cfg.ema_tau

            with batch_csv.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["epoch", "step", "rows", "loss", "ema_tau"])

                batches = train_loader.batches(cfg.batch_size, shuffle=True, seed=cfg.seed + epoch)
                for step, (x_num, x_cat, _) in enumerate(
                    progress(batches, train_loader.count, f"T-JEPA pretraining epoch {epoch + 1}"),
                    start=1,
                ):
                    x_cont_t = x_num.to(self.device)
                    x_cat_t = x_cat.to(self.device).long()
                    ctx_masks, tgt_masks = sampler(
                        x_cont_t.size(0), self.model.num_tokens, self.device
                    )

                    optimizer.zero_grad()
                    out = self.model.pretrain_step(
                        x_cat=x_cat_t,
                        x_cont=x_cont_t,
                        ctx_masks=ctx_masks,
                        tgt_masks=tgt_masks,
                        step=global_step,
                        log_collapse=(step == diagnostic_step),
                    )
                    loss_tensor = out["loss"]
                    if not torch.isfinite(loss_tensor):
                        raise RuntimeError("Non-finite JEPA pretraining loss encountered")
                    loss_tensor.backward()
                    optimizer.step()
                    last_tau = self.model.update_target_encoder(step=global_step)

                    rows = x_cont_t.size(0)
                    loss_val = float(loss_tensor.item())
                    if "collapse" in out:
                        last_collapse = out["collapse"]

                    writer.writerow([epoch + 1, step, rows, loss_val, last_tau])
                    total_loss += loss_val * rows
                    total_rows += rows
                    global_step += 1

            val_loss = None
            val_collapse = None
            if "validation" in self.loaders:
                self.model.context_encoder.eval()
                self.model.predictor.eval()
                self.model.target_encoder.eval()
                v_loss_sum, v_rows = 0.0, 0
                with torch.no_grad():
                    validation = self.loaders["validation"]
                    for vx_num, vx_cat, _ in progress(
                        validation.batches(cfg.batch_size), validation.count, "T-JEPA validation"
                    ):
                        vx_cont_t = vx_num.to(self.device)
                        vx_cat_t = vx_cat.to(self.device).long()
                        v_ctx, v_tgt = sampler(vx_cont_t.size(0), self.model.num_tokens, self.device)
                        v_out = self.model.pretrain_step(
                            x_cat=vx_cat_t,
                            x_cont=vx_cont_t,
                            ctx_masks=v_ctx,
                            tgt_masks=v_tgt,
                            step=global_step,
                            log_collapse=(v_rows + len(vx_num) == validation.count),
                        )
                        v_loss_sum += float(v_out["loss"].item()) * vx_cont_t.size(0)
                        v_rows += vx_cont_t.size(0)
                        val_collapse = v_out.get("collapse")
                val_loss = v_loss_sum / max(1, v_rows)
            record = {
                "epoch": epoch + 1,
                "loss": total_loss / max(1, total_rows),
                "ema_tau": last_tau,
                "collapse": last_collapse,
                "val_loss": val_loss,
                "val_collapse": val_collapse,
            }
            metrics_history.append(record)
            save_pretraining(last, self.model, optimizer, metrics_history, settings)
            print(
                f"[Pretrain] epoch={epoch + 1}/{cfg.pretrain_epochs} "
                f"loss={record['loss']:.4f} collapse={last_collapse}"
            )

        return metrics_history

    @torch.no_grad()
    def evaluate_split(
        self,
        split: str,
        writer: csv.writer | None = None,
        epoch: int | None = None,
        phase: str | None = None,
        max_batches: int | None = None,
    ) -> dict[str, dict[str, float]]:
        """Evaluate JEPA delta_rtt predictions against zero_change and training_median baselines."""
        assert self.model is not None and self.preprocessor is not None
        loader = self.loaders.get(split)
        if loader is None or not loader.include_targets:
            raise ValueError(f"Split '{split}' is unavailable or lacks targets for evaluation")

        totals = {
            "jepa": [0.0, 0.0],
            "zero_change": [0.0, 0.0],
            "training_median": [0.0, 0.0],
        }
        count = 0
        center = getattr(self.preprocessor, "target_center", 0.0)

        self.model.eval()
        source = self.frozen.get(split, loader)
        batches = source.batches(self.config.batch_size, shuffle=max_batches is not None, seed=self.config.seed)
        if max_batches is None:
            batches = progress(batches, source.count, f"T-JEPA scoring {split}")
        for batch_idx, (x_num, x_cat, labels) in enumerate(batches, start=1):
            if labels is None:
                continue
            raw_labels = np.asarray(labels, dtype=np.float64)
            if x_cat is None:
                predictions = self.model.rtt_head(x_num.to(self.device)).squeeze(-1)
            else:
                predictions = self.model.predict_delta_rtt(
                    x_cat=x_cat.to(self.device).long(),
                    x_cont=x_num.to(self.device),
                    use_target_encoder=self.config.use_target_encoder,
                )
            jepa_preds = self._unscale_predictions(predictions.cpu().numpy())
            preds_by_model = {
                "jepa": jepa_preds,
                "zero_change": np.zeros_like(raw_labels),
                "training_median": np.full_like(raw_labels, center),
            }
            for name, pred_vals in preds_by_model.items():
                err = pred_vals - raw_labels
                totals[name][0] += float(np.abs(err).sum())
                totals[name][1] += float(np.square(err).sum())

            count += len(raw_labels)
            if writer is not None:
                abs_err = np.abs(jepa_preds - raw_labels)
                writer.writerow([
                    epoch,
                    phase,
                    batch_idx,
                    len(raw_labels),
                    float(abs_err.mean()),
                    float(np.sqrt(np.square(abs_err).mean())),
                ])
            if max_batches is not None and batch_idx >= max_batches:
                break

        if count == 0:
            raise ValueError(f"Cannot score {split} without labeled rows.")
        return {
            name: {"mae": abs_sum / count, "rmse": (sq_sum / count) ** 0.5}
            for name, (abs_sum, sq_sum) in totals.items()
        }

    def _checkpoint_config(self) -> dict:
        return {
            key: str(value) if isinstance(value, Path) else value
            for key, value in asdict(self.config).items() if not callable(value)
        }

    def save_checkpoint(self, path: Path, epoch: int, best_mae: float, *, training=None) -> None:
        """Save weights atomically. The latest checkpoint also carries the state for resume."""
        assert self.model is not None and self.preprocessor_hash is not None
        state = {
            "epoch": epoch, "best_mae": best_mae, "preprocessor_hash": self.preprocessor_hash,
            "config": self._checkpoint_config(), "model": self.model.state_dict(),
        }
        if training is not None:
            state["training"] = training
        tmp_path = path.with_suffix(".tmp")
        torch.save(state, tmp_path)
        tmp_path.replace(path)

    def _restore_checkpoint(self, path: Path) -> dict:
        assert self.model is not None and self.preprocessor_hash is not None
        # RNG state tensors must stay on CPU, including the saved CUDA RNG state.
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state.get("preprocessor_hash") != self.preprocessor_hash:
            raise ValueError("Checkpoint preprocessor_hash does not match active dataset")
        self.model.load_state_dict(state["model"])
        return state

    def load_checkpoint(self, path: Path) -> tuple[int, float]:
        """Load a checkpoint for scoring, including older weights-only checkpoints."""
        state = self._restore_checkpoint(path)
        return int(state["epoch"]), float(state["best_mae"])

    def finetune_and_evaluate(self, log_dir: Path, resume: bool = False) -> dict:
        """Phase 2 & 3: Supervised delta_rtt training, validation selection, and test evaluation."""
        assert self.model is not None
        cfg = self.config
        if cfg.patience < 0:
            raise ValueError("patience must be non-negative")

        last_path = log_dir / "last.pt"
        best_path = log_dir / "best.pt"
        history_path = log_dir / "history.json"
        results_path = log_dir / "results.json"

        epoch_done = 0
        best_mae = float("inf")
        best_epoch: int | None = None
        history: list[dict] = []

        param_groups = [{"params": self.model.rtt_head.parameters(), "lr": cfg.head_lr}]
        if not cfg.freeze_encoder:
            active_enc = (
                self.model.target_encoder if cfg.use_target_encoder else self.model.context_encoder
            )
            param_groups.append({"params": active_enc.parameters(), "lr": cfg.encoder_lr})

        optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg.finetune_weight_decay)

        validation = self.loaders.get("validation")
        if validation is None or not validation.include_targets:
            raise ValueError("Validation labels are required for checkpoint selection.")
        training = self.loaders["train"]
        if not training.include_targets:
            raise ValueError("Training labels are required for RTT fine-tuning.")
        pair_ids = {"train": training.pair_id, "validation": validation.pair_id}
        if resume:
            checkpoint = self._restore_checkpoint(last_path)
            saved = checkpoint.get("training")
            if saved is None:
                raise ValueError("This older checkpoint has no optimizer state for resume. Start a new run.")
            if saved["pair_ids"] != pair_ids or saved["device_type"] != self.device.type:
                raise ValueError("Resume requires the same prepared training and validation files and device type.")
            # Prepared files and the resolved device type were checked above.
            runtime_settings = {
                "output_dir", "dataset_dir", "prepared_dir", "device",
                "save_plots", "include_test", "finetune_epochs", "cache_embeddings",
            }
            for key, value in self._checkpoint_config().items():
                if key not in runtime_settings and value != checkpoint["config"].get(key):
                    raise ValueError(f"Cannot resume with a different {key}")
            epoch_done = checkpoint["epoch"]
            if cfg.finetune_epochs < epoch_done:
                raise ValueError("Requested fewer epochs than the checkpoint already completed.")
            best_mae, best_epoch = checkpoint["best_mae"], saved["best_epoch"]
            history = saved["history"]
            optimizer.load_state_dict(saved["optimizer"])
            torch.set_rng_state(saved["torch_rng"])
            if self.device.type == "cuda":
                torch.cuda.set_rng_state(saved["cuda_rng"], self.device)
            # last.pt is committed first. Repair best.pt and history after an interrupted write.
            if best_epoch == epoch_done:
                self.save_checkpoint(best_path, best_epoch, best_mae)
            elif not best_path.exists():
                raise ValueError("The earlier validation-selected best.pt is missing.")
            history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
            del saved, checkpoint

        epochs_without_improvement = epoch_done - (best_epoch or 0)
        stopped_early = bool(cfg.patience and epochs_without_improvement >= cfg.patience)
        if cfg.cache_embeddings and cfg.freeze_encoder and not stopped_early and epoch_done < cfg.finetune_epochs:
            self.model.eval()

            def encode(numbers, categories):
                return self.model.encode_flow(
                    categories.to(self.device), numbers.to(self.device),
                    use_target_encoder=cfg.use_target_encoder, freeze_encoder=True,
                )

            for split in ("train", "validation"):
                self.frozen[split] = FrozenBatches(self.loaders[split], encode, split)
            training = self.frozen["train"]
        for epoch in range(epoch_done, cfg.finetune_epochs):
            if stopped_early:
                break
            batch_csv = log_dir / f"finetune_batches_epoch_{epoch + 1}.csv"
            train_abs = 0.0
            train_sq = 0.0
            train_rows = 0

            with batch_csv.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["epoch", "phase", "batch", "rows", "mae", "rmse"])

                batches = training.batches(cfg.batch_size, shuffle=True, seed=cfg.seed + 1000 + epoch)
                for batch_idx, (x_num, x_cat, labels) in enumerate(
                    progress(batches, training.count, f"T-JEPA supervised epoch {epoch + 1}"),
                    start=1,
                ):
                    if labels is None:
                        continue
                    raw_labels = np.asarray(labels, dtype=np.float64)
                    scaled_targets = torch.from_numpy(
                        self._scale_targets(raw_labels).astype(np.float32)
                    ).to(self.device)

                    optimizer.zero_grad()
                    if x_cat is None:
                        ft_out = self.model.probe_step(x_num.to(self.device), scaled_targets)
                    else:
                        ft_out = self.model.finetune_step(
                            x_cat=x_cat.to(self.device).long(),
                            x_cont=x_num.to(self.device),
                            target_delta_rtt=scaled_targets,
                            use_target_encoder=cfg.use_target_encoder,
                            freeze_encoder=cfg.freeze_encoder,
                        )
                    loss_tensor = ft_out["loss"]
                    if not torch.isfinite(loss_tensor):
                        raise RuntimeError("Non-finite fine-tuning loss encountered")
                    loss_tensor.backward()
                    optimizer.step()

                    unscaled_pred = self._unscale_predictions(
                        ft_out["pred_delta_rtt"].detach().cpu().numpy()
                    )
                    err = unscaled_pred - raw_labels
                    batch_mae = float(np.abs(err).mean())
                    batch_rmse = float(np.sqrt(np.square(err).mean()))
                    rows = len(raw_labels)

                    writer.writerow([epoch + 1, "train_step", batch_idx, rows, batch_mae, batch_rmse])
                    train_abs += float(np.abs(err).sum())
                    train_sq += float(np.square(err).sum())
                    train_rows += rows

                train_eval = self.evaluate_split(
                    "train",
                    writer=writer,
                    epoch=epoch + 1,
                    phase="train_eval",
                    max_batches=cfg.max_eval_train_batches,
                )
                val_metrics = self.evaluate_split(
                    "validation", writer=writer, epoch=epoch + 1, phase="validation"
                )

            train_step_summary = {
                "mae": train_abs / max(1, train_rows),
                "rmse": (train_sq / max(1, train_rows)) ** 0.5,
            }

            current_metric = val_metrics["jepa"]["mae"]
            if not np.isfinite(current_metric):
                raise ValueError("Non-finite validation MAE cannot select a checkpoint.")
            if current_metric < best_mae:
                best_mae = current_metric
                best_epoch = epoch + 1
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            history.append({
                "epoch": epoch + 1,
                "train_step": train_step_summary,
                "train_eval": train_eval["jepa"],
                "validation": val_metrics["jepa"],
            })
            resume_state = {
                "optimizer": optimizer.state_dict(), "torch_rng": torch.get_rng_state(),
                "device_type": self.device.type, "pair_ids": pair_ids,
                "best_epoch": best_epoch, "history": history,
            }
            if self.device.type == "cuda":
                resume_state["cuda_rng"] = torch.cuda.get_rng_state(self.device)
            self.save_checkpoint(last_path, epoch + 1, best_mae, training=resume_state)
            if best_epoch == epoch + 1:
                self.save_checkpoint(best_path, best_epoch, best_mae)
            history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
            # plot
            if self.plotter is not None:
                self.plotter.plot_finetuning(
                    history, best_epoch=best_epoch, freeze_encoder=cfg.freeze_encoder
                )
            print(f"[Finetune] epoch={epoch + 1}/{cfg.finetune_epochs} metric_mae={current_metric:.4f}")

            if cfg.patience and epochs_without_improvement >= cfg.patience:
                stopped_early = True
                break

        if not best_path.exists():
            raise ValueError(
                "Cannot finalize evaluation without validation labels and a validation-selected best checkpoint."
            )

        print(f"Best checkpoint saved at epoch {best_epoch} with MAE={best_mae:.4f}")
        best_epoch, _ = self.load_checkpoint(best_path)

        results: dict = {
            "rows": {split: reader.count for split, reader in self.loaders.items()},
            "validation_pair_id": self.loaders["validation"].pair_id,
            "preprocessor_hash": self.preprocessor_hash,
            "best_epoch": best_epoch,
            "stopped_epoch": history[-1]["epoch"] if history else epoch_done,
            "stop_reason": "early_stopping" if stopped_early else "max_epochs",
            "config": self._checkpoint_config(),
            "validation": self.evaluate_split("validation"),
        }
        if "test" in self.loaders and self.loaders["test"].include_targets:
            results["test"] = self.evaluate_split("test")
            results["test_pair_id"] = self.loaders["test"].pair_id

        pending_results = results_path.with_suffix(".tmp")
        pending_results.write_text(json.dumps(results, indent=2), encoding="utf-8")
        pending_results.replace(results_path)
        if self.plotter is not None:
            self.plotter.plot_inference_baselines(results)
        print(json.dumps(results, indent=2))
        return results

    def run(self, resume: bool = False) -> dict:
        """Execute full JEPA workflow: prepare -> pretrain -> finetune & evaluate."""
        self._validate_output_dir(resume=resume)
        torch.manual_seed(self.config.seed)
        np.random.seed(self.config.seed)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        try:
            continuing = resume and (self.output_dir / "last.pt").is_file()
            if resume and not continuing and (self.output_dir / "best.pt").is_file():
                raise ValueError("Cannot resume from an older best.pt without training state.")
            cache = Path(self.config.prepared_dir or self.output_dir / "prepared_cache").expanduser()
            if resume and (cache / "preparation.json").is_file():
                prep_dir = cache
            else:
                prep_dir = self.prepare_cache()
            prep_file = prep_dir / "preprocessor.json"
            self.preprocessor = FullPreprocessor.load(prep_file)
            self.preprocessor_hash = hashlib.sha256(prep_file.read_bytes()).hexdigest()
            self._open_loaders(prep_dir)

            estimated_batches = max(1, self.loaders["train"].batch_count(self.config.batch_size))
            total_pretrain_steps = self.config.pretrain_epochs * estimated_batches
            self.model = self.build_model(total_pretrain_steps=total_pretrain_steps)

            if not continuing:
                pretrain_history = self.pretrain(self.output_dir)
                (self.output_dir / "pretrain_history.json").write_text(
                    json.dumps(pretrain_history, indent=2), encoding="utf-8"
                )
                if self.plotter is not None:
                    self.plotter.plot_pretraining(pretrain_history)
            return self.finetune_and_evaluate(self.output_dir, resume=continuing)
        finally:
            self.close()


def parse_args() -> JepaExperimentConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prepared-dir", type=Path, default=None)
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--full-prep", action="store_true", help="Use prepare.py full flow instead of sample")
    parser.add_argument("--sample-train-rows", type=int, default=2000)
    parser.add_argument("--sample-val-rows", type=int, default=500)
    parser.add_argument("--sample-hash-threshold", type=int, default=100)

    parser.add_argument("--batch-size", type=int, default=JepaExperimentConfig.batch_size)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--device", type=str, default="auto")

    parser.add_argument("--encoder-depth", type=int, default=2)
    parser.add_argument("--predictor-embed-dim", type=int, default=48)
    parser.add_argument("--predictor-depth", type=int, default=2)
    parser.add_argument("--predictor-num-heads", type=int, default=4)
    parser.add_argument("--head-hidden-dim", type=int, default=128)

    parser.add_argument("--pretrain-epochs", type=int, default=2)
    parser.add_argument("--pretrain-lr", type=float, default=1e-3)
    parser.add_argument("--pretrain-weight-decay", type=float, default=0.0)
    parser.add_argument("--context-ratio", type=float, default=0.6)
    parser.add_argument("--target-ratio", type=float, default=0.4)
    parser.add_argument("--ema-tau", type=float, default=0.996)
    parser.add_argument("--ema-tau-end", type=float, default=0.999)
    parser.add_argument("--loss-type", choices=("smooth_l1", "mse", "l1"), default="smooth_l1")
    parser.add_argument("--huber-beta", type=float, default=1.0)
    parser.add_argument("--no-normalize-targets", action="store_true")

    parser.add_argument("--finetune-epochs", type=int, default=2)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--encoder-lr", type=float, default=1e-4)
    parser.add_argument("--finetune-weight-decay", type=float, default=0.0)
    parser.add_argument("--unfreeze-encoder", action="store_true")
    parser.add_argument("--cache-embeddings", action="store_true", help="Cache frozen train and validation encodings in RAM")
    parser.add_argument("--use-context-encoder", action="store_true")
    parser.add_argument("--resume", action="store_true")

    args = parser.parse_args()
    cfg = JepaExperimentConfig(
        output_dir=args.output_dir,
        prepared_dir=args.prepared_dir,
        dataset_dir=args.dataset_dir,
        use_sample_prep=not args.full_prep,
        sample_train_rows=args.sample_train_rows,
        sample_val_rows=args.sample_val_rows,
        sample_hash_threshold=args.sample_hash_threshold,
        batch_size=args.batch_size,
        seed=args.seed,
        patience=args.patience,
        device=args.device,
        encoder_depth=args.encoder_depth,
        predictor_embed_dim=args.predictor_embed_dim,
        predictor_depth=args.predictor_depth,
        predictor_num_heads=args.predictor_num_heads,
        head_hidden_dim=args.head_hidden_dim,
        pretrain_epochs=args.pretrain_epochs,
        pretrain_lr=args.pretrain_lr,
        pretrain_weight_decay=args.pretrain_weight_decay,
        context_ratio=args.context_ratio,
        target_ratio=args.target_ratio,
        ema_tau=args.ema_tau,
        ema_tau_end=args.ema_tau_end,
        loss_type=args.loss_type,
        huber_beta=args.huber_beta,
        normalize_targets=not args.no_normalize_targets,
        finetune_epochs=args.finetune_epochs,
        head_lr=args.head_lr,
        encoder_lr=args.encoder_lr,
        finetune_weight_decay=args.finetune_weight_decay,
        freeze_encoder=not args.unfreeze_encoder,
        cache_embeddings=args.cache_embeddings,
        use_target_encoder=not args.use_context_encoder,
    )
    cfg._resume = args.resume  # type: ignore[attr-defined]
    return cfg


def main() -> None:
    cfg = parse_args()
    resume = getattr(cfg, "_resume", False)
    JepaPipelineRunner(cfg).run(resume=resume)


if __name__ == "__main__":
    main()
