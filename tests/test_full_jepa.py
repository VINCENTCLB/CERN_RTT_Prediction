import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import shutil
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from MLP.prepare_sample import prepare_sample
from T_JEPA.batch_JEPA import LabeledBatches, new_pair_metadata
from T_JEPA.JEPA import JEPA
from architecture.model import ftransformer_tiny, netflow_predictor
from processing.preprocessor import FullPreprocessor
from processing.feature_builder import FeatureBuilder

def sample_disjoint_masks(
    batch_size: int, num_tokens: int, num_ctx: int, num_tgt: int, device: torch.device
):
    """Sample disjoint visible context (ctx_idx) and masked target (tgt_idx) token indices."""
    assert num_ctx + num_tgt <= num_tokens, "num_ctx + num_tgt cannot exceed num_tokens"
    ctx_masks = torch.zeros((batch_size, num_ctx), dtype=torch.long, device=device)
    tgt_masks = torch.zeros((batch_size, num_tgt), dtype=torch.long, device=device)
    for b in range(batch_size):
        perm = torch.randperm(num_tokens, device=device)
        ctx_masks[b] = torch.sort(perm[:num_ctx]).values
        tgt_masks[b] = torch.sort(perm[num_ctx : num_ctx + num_tgt]).values
    return ctx_masks, tgt_masks


def write_split_cache(df: pd.DataFrame, preprocessor: FullPreprocessor, out_dir: Path, split: str):
    """Transform a split DataFrame into {split}_features.parquet and {split}_targets.parquet."""
    numbers, categories = preprocessor.transform(df)
    numbers = np.asarray(numbers, dtype=np.float32)
    categories = np.asarray(categories, dtype=np.int64)
    n_rows = len(df)
    ids = pa.array(np.arange(n_rows, dtype=np.int64))

    metadata = new_pair_metadata(split)
    feat_schema = pa.schema([
        ("row_id", pa.int64()),
        ("x_num", pa.list_(pa.float32(), numbers.shape[1])),
        ("x_cat", pa.list_(pa.int64(), categories.shape[1])),
    ], metadata=metadata)
    with pq.ParquetWriter(out_dir / f"{split}_features.parquet", feat_schema) as writer:
        writer.write_table(
            pa.table({
                "row_id": ids,
                "x_num": pa.FixedSizeListArray.from_arrays(
                    pa.array(numbers.reshape(-1), type=pa.float32()), numbers.shape[1]
                ),
                "x_cat": pa.FixedSizeListArray.from_arrays(
                    pa.array(categories.reshape(-1), type=pa.int64()), categories.shape[1]
                ),
            })
        )

    tgt_schema = pa.schema([("row_id", pa.int64()), ("y", pa.float64())], metadata=metadata)
    with pq.ParquetWriter(out_dir / f"{split}_targets.parquet", tgt_schema) as writer:
        writer.write_table(
            pa.table({
                "row_id": ids,
                "y": pa.array(df["delta_rtt"].to_numpy(dtype=np.float64), type=pa.float64()),
            })
        )


class TinyJepaPipelineTest:
    """End-to-end JEPA test on a small sample mirroring the MLP run structure."""

    def __init__(
        self,
        dataset_dir: Path,
        work_dir: Path,
        train_rows: int = 2000,
        validation_rows: int = 500,
        hash_threshold: int = 100,
        pretrain_epochs: int = 2,
        finetune_epochs: int = 2,
        batch_size: int = 128,
        seed: int = 42,
        patience: int = 2,
    ):
        self.dataset_dir = Path(dataset_dir).expanduser().resolve()
        self.work_dir = Path(work_dir).expanduser().resolve()
        self.train_rows = train_rows
        self.validation_rows = validation_rows
        self.hash_threshold = hash_threshold
        self.pretrain_epochs = pretrain_epochs
        self.finetune_epochs = finetune_epochs
        self.batch_size = batch_size
        self.seed = seed
        self.patience = patience
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.raw_sample_dir = self.work_dir / "raw_sample"
        self.cache_dir = self.work_dir / "cache"
        self.run_dir = self.work_dir / "run_outputs"
        self.loaders: dict[str, LabeledBatches] = {}

    def prepare_data(self):
        if self.raw_sample_dir.exists():
            for child in self.raw_sample_dir.iterdir():
                child.unlink()
            self.raw_sample_dir.rmdir()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.run_dir.mkdir(parents=True, exist_ok=True)

        prepare_sample(
            dataset_dir=self.dataset_dir,
            output_dir=self.raw_sample_dir,
            train_rows=self.train_rows,
            validation_rows=self.validation_rows,
            threshold=self.hash_threshold,
            seed=self.seed,
        )

        # FlowData(root) expects <root>/student_dataset/splits.json and <root>/student_dataset/flows.parquet
        sample_student_dir = self.work_dir / "sample_dataset" / "student_dataset"
        sample_student_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.dataset_dir / "splits.json", sample_student_dir / "splits.json")

        train_df = pq.read_table(self.raw_sample_dir / "train.parquet").to_pandas()
        val_df = pq.read_table(self.raw_sample_dir / "validation.parquet").to_pandas()
        combined_raw = pd.concat([train_df, val_df], ignore_index=True)
        pq.write_table(
            pa.Table.from_pandas(combined_raw, preserve_index=False),
            sample_student_dir / "flows.parquet",
        )

        built_source = self.work_dir / "sample_built.parquet"
        builder = FeatureBuilder(self.work_dir / "sample_dataset")
        try:
            builder.build(output=built_source, eligible_only=False)
        finally:
            builder.data.con.close()

        built_df = pq.read_table(built_source).to_pandas()
        built_df = built_df[np.isfinite(built_df["delta_rtt"])].reset_index(drop=True)
        built_train = built_df[built_df["split"] == "train"].reset_index(drop=True)
        built_val = built_df[built_df["split"] == "validation"].reset_index(drop=True)

        # Save filtered built_df so FullPreprocessor.fit(...) sees split = 'train'
        filtered_source = self.work_dir / "sample_built_filtered.parquet"
        pq.write_table(pa.Table.from_pandas(built_df, preserve_index=False), filtered_source)

        self.preprocessor = FullPreprocessor()
        self.preprocessor.fit(filtered_source)
        prep_path = self.cache_dir / "preprocessor.json"
        self.preprocessor.save(prep_path)
        self.preprocessor_hash = hashlib.sha256(prep_path.read_bytes()).hexdigest()

        write_split_cache(built_train, self.preprocessor, self.cache_dir, "train")
        write_split_cache(built_val, self.preprocessor, self.cache_dir, "validation")
        counts = {"train": len(train_df), "validation": len(val_df)}
        (self.cache_dir / "preparation.json").write_text(
            json.dumps(
                {
                    "counts": counts,
                    "numeric_columns": self.preprocessor.numeric_columns,
                    "category_columns": self.preprocessor.category_columns,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def build_model(self):
        torch.manual_seed(self.seed)
        num_cont = len(self.preprocessor.numeric_columns)
        cat_sizes = self.preprocessor.category_sizes()

        context_encoder = ftransformer_tiny(
            cat_cardinalities=cat_sizes,
            num_continuous=num_cont,
            depth=2,
        )
        predictor = netflow_predictor(
            num_tokens=context_encoder.num_tokens,
            embed_dim=context_encoder.embed_dim,
            predictor_embed_dim=48,
            depth=2,
            num_heads=4,
        )
        if not hasattr(predictor, "num_tokens"):
            predictor.num_tokens = context_encoder.num_tokens
        if not hasattr(predictor, "embed_dim"):
            predictor.embed_dim = context_encoder.embed_dim

        total_steps = max(
            1,
            self.pretrain_epochs
            * max(1, (self.train_rows + self.batch_size - 1) // self.batch_size),
        )
        self.model = JEPA(
            context_encoder=context_encoder,
            predictor=predictor,
            ema_tau=0.99,
            ema_tau_end=0.999,
            total_steps=total_steps,
            loss_type="smooth_l1",
            normalize_targets=True,
        ).to(self.device)
        self.model.center = self.preprocessor.target_center
        self.model.scale = self.preprocessor.target_scale

    def open_loaders(self, include_targets: bool):
        self.close_loaders()
        num_cont = len(self.preprocessor.numeric_columns)
        cat_sizes = self.preprocessor.category_sizes()
        for split in ("train", "validation"):
            self.loaders[split] = LabeledBatches(
                self.cache_dir, split, num_cont, cat_sizes, include_targets=include_targets
            )

    def close_loaders(self):
        for reader in self.loaders.values():
            reader.close()
        self.loaders.clear()

    def evaluate_delta_rtt(self, split: str) -> dict[str, dict[str, float]]:
        totals = {
            "jepa": [0.0, 0.0],
            "zero_change": [0.0, 0.0],
            "training_median": [0.0, 0.0],
        }
        count = 0
        for x_num, x_cat, labels in self.loaders[split].batches(self.batch_size, shuffle=False):
            scaled_pred = self.model.predict_delta_rtt(
                x_cat.to(self.device).long(), x_num.to(self.device), use_target_encoder=True
            ).cpu().numpy()
            pred_source_units = scaled_pred * self.model.scale + self.model.center
            target_np = np.asarray(labels, dtype=np.float64)

            preds = {
                "jepa": pred_source_units,
                "zero_change": np.zeros(len(target_np)),
                "training_median": np.full(len(target_np), self.model.center),
            }
            for name, values in preds.items():
                err = values - target_np
                totals[name][0] += float(np.abs(err).sum())
                totals[name][1] += float(np.square(err).sum())
            count += len(target_np)

        return {
            name: {"mae": abs_err / count, "rmse": (sq_err / count) ** 0.5}
            for name, (abs_err, sq_err) in totals.items()
        }

    def checkpoint(self, path: Path, epoch: int, best_mae: float):
        state = {
            "epoch": epoch,
            "best_mae": best_mae,
            "preprocessor_hash": self.preprocessor_hash,
            "jepa": self.model.state_dict(),
        }
        tmp = path.with_suffix(".tmp")
        torch.save(state, tmp)
        tmp.replace(path)

    def restore(self, path: Path):
        state = torch.load(path, map_location=self.device, weights_only=False)
        if state["preprocessor_hash"] != self.preprocessor_hash:
            raise ValueError("Checkpoint preprocessing does not match cached data")
        self.model.load_state_dict(state["jepa"])
        return state["epoch"], state["best_mae"]

    def run_pretrain(self):
        self.open_loaders(include_targets=False)
        optimizer = torch.optim.AdamW(
            list(self.model.context_encoder.parameters()) + list(self.model.predictor.parameters()),
            lr=1e-3,
        )
        num_tokens = self.model.num_tokens
        num_ctx = max(1, int(0.6 * num_tokens))
        num_tgt = max(1, num_tokens - num_ctx)
        global_step = 0
        pretrain_history = []

        try:
            for epoch in range(self.pretrain_epochs):
                total_loss = 0.0
                steps = 0
                last_collapse = {}
                for x_num, x_cat, _ in self.loaders["train"].batches(
                    self.batch_size, shuffle=True, seed=self.seed + epoch
                ):
                    ctx_masks, tgt_masks = sample_disjoint_masks(
                        x_num.size(0), num_tokens, num_ctx, num_tgt, self.device
                    )
                    optimizer.zero_grad()
                    out = self.model.pretrain_step(
                        x_cat=x_cat.to(self.device).long(),
                        x_cont=x_num.to(self.device),
                        ctx_masks=ctx_masks,
                        tgt_masks=tgt_masks,
                        step=global_step,
                        log_collapse=(global_step % 10 == 0),
                    )
                    assert torch.isfinite(out["loss"]), "Non-finite JEPA pretraining loss"
                    out["loss"].backward()
                    optimizer.step()
                    self.model.update_target_encoder(step=global_step)

                    total_loss += float(out["loss"].item())
                    steps += 1
                    global_step += 1
                    if "collapse" in out:
                        last_collapse = out["collapse"]

                avg_loss = total_loss / max(1, steps)
                pretrain_history.append({
                    "epoch": epoch + 1,
                    "pretrain_loss": avg_loss,
                    "collapse": last_collapse,
                })
                print(
                    f"[Pretrain] epoch={epoch + 1}/{self.pretrain_epochs} "
                    f"loss={avg_loss:.4f} collapse={last_collapse}"
                )
        finally:
            self.close_loaders()

        (self.run_dir / "pretrain_history.json").write_text(
            json.dumps(pretrain_history, indent=2), encoding="utf-8"
        )

    def run_finetune_and_eval(self):
        self.open_loaders(include_targets=True)
        optimizer = torch.optim.AdamW(self.model.rtt_head.parameters(), lr=1e-3)
        best_path = self.run_dir / "best.pt"
        last_path = self.run_dir / "last.pt"
        best_mae = float("inf")
        no_improve = 0
        history = []

        try:
            for epoch in range(self.finetune_epochs):
                batch_csv = self.run_dir / f"finetune_batches_epoch_{epoch + 1}.csv"
                train_abs = 0.0
                train_sq = 0.0
                train_n = 0

                with batch_csv.open("w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(["epoch", "phase", "batch", "rows", "mae", "rmse"])

                    for batch_idx, (x_num, x_cat, y) in enumerate(
                        self.loaders["train"].batches(
                            self.batch_size, shuffle=True, seed=self.seed + 100 + epoch
                        ),
                        start=1,
                    ):
                        target_np = np.asarray(y, dtype=np.float64)
                        scaled_target = ((target_np - self.model.center) / self.model.scale).astype(
                            np.float32
                        )
                        target_t = torch.from_numpy(scaled_target).to(self.device)

                        optimizer.zero_grad()
                        ft_out = self.model.finetune_step(
                            x_cat=x_cat.to(self.device).long(),
                            x_cont=x_num.to(self.device),
                            target_delta_rtt=target_t,
                            use_target_encoder=True,
                            freeze_encoder=True,
                        )
                        assert torch.isfinite(ft_out["loss"]), "Non-finite fine-tuning loss"
                        ft_out["loss"].backward()
                        optimizer.step()

                        pred_source = (
                            ft_out["pred_delta_rtt"].detach().cpu().numpy() * self.model.scale
                            + self.model.center
                        )
                        err = pred_source - target_np
                        b_mae = float(np.mean(np.abs(err)))
                        b_rmse = float(np.sqrt(np.mean(err**2)))
                        writer.writerow([epoch + 1, "train_step", batch_idx, len(target_np), b_mae, b_rmse])
                        train_abs += float(np.abs(err).sum())
                        train_sq += float(np.square(err).sum())
                        train_n += len(target_np)

                val_metrics = self.evaluate_delta_rtt("validation")
                val_mae = val_metrics["jepa"]["mae"]
                if val_mae < best_mae:
                    best_mae = val_mae
                    no_improve = 0
                    self.checkpoint(best_path, epoch + 1, best_mae)
                else:
                    no_improve += 1
                self.checkpoint(last_path, epoch + 1, best_mae)

                history.append({
                    "epoch": epoch + 1,
                    "train_step": {
                        "mae": train_abs / max(1, train_n),
                        "rmse": (train_sq / max(1, train_n)) ** 0.5,
                    },
                    "validation": val_metrics["jepa"],
                })
                print(f"[Finetune] epoch={epoch + 1}/{self.finetune_epochs} val_mae={val_mae:.4f}")
                if self.patience and no_improve >= self.patience:
                    break

            if best_path.exists():
                self.restore(best_path)
            final_val = self.evaluate_delta_rtt("validation")
            results = {
                "rows": {k: v.count for k, v in self.loaders.items()},
                "seed": self.seed,
                "batch_size": self.batch_size,
                "validation": final_val,
            }
            (self.run_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
            print(json.dumps(results, indent=2))
            return results
        finally:
            self.close_loaders()

    def run(self):
        self.prepare_data()
        self.build_model()
        self.run_pretrain()
        return self.run_finetune_and_eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=REPO_ROOT / "student_dataset")
    parser.add_argument("--work-dir", type=Path, default=REPO_ROOT / "jepa_smoke_run")
    parser.add_argument("--train-rows", type=int, default=2000)
    parser.add_argument("--validation-rows", type=int, default=500)
    parser.add_argument("--hash-threshold", type=int, default=100)
    parser.add_argument("--pretrain-epochs", type=int, default=2)
    parser.add_argument("--finetune-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=2)
    args = parser.parse_args()

    TinyJepaPipelineTest(
        dataset_dir=args.dataset_dir,
        work_dir=args.work_dir,
        train_rows=args.train_rows,
        validation_rows=args.validation_rows,
        hash_threshold=args.hash_threshold,
        pretrain_epochs=args.pretrain_epochs,
        finetune_epochs=args.finetune_epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        patience=args.patience,
    ).run()


if __name__ == "__main__":
    main()
