"""Compare T-JEPA encoder widths and depths on a fixed prepared validation split."""

import argparse
from dataclasses import dataclass, replace
from functools import partial
from itertools import product
from pathlib import Path

import pandas as pd
from torch import nn

from architecture.blocks import FlowVisionTransformer
from architecture.model import FTRANSFORMER_ATTN_HEADS
from T_JEPA.run_JEPA import JepaExperimentConfig
from T_JEPA.sweep import run_sweep

HEADS = FTRANSFORMER_ATTN_HEADS["tiny"]


@dataclass
class ArchitectureConfig(JepaExperimentConfig):
    """Keep the tiny encoder settings while making the width explicit in checkpoints."""

    encoder_embed_dim: int = 96
    encoder_variant: str = "custom"
    include_test: bool = False
    save_plots: bool = False

    def __post_init__(self):
        # run_sweep replaces the seed for each run. Rebuild the factory on replace.
        self.encoder_builder = partial(
            FlowVisionTransformer,
            embed_dim=self.encoder_embed_dim,
            depth=self.encoder_depth,
            num_heads=HEADS,
            mlp_ratio=4,
            qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
            seed=self.seed,
        )


def run_grid(config: ArchitectureConfig, dims, depths, seeds):
    """Run the same seed list in each cell and rank cells by mean validation MAE."""
    if config.prepared_dir is None:
        raise ValueError("Provide one prepared cache shared by all configurations")
    if not dims or len(set(dims)) != len(dims) or any(d < 1 or d % HEADS for d in dims):
        raise ValueError(f"Use distinct positive widths divisible by {HEADS}")
    if not depths or len(set(depths)) != len(depths) or min(depths) < 1:
        raise ValueError("Use distinct positive encoder depths")

    root = config.output_dir
    root.mkdir(parents=True, exist_ok=False)
    cells = []
    for dim, depth in product(dims, depths):
        directory = root / f"dim-{dim}-depth-{depth}"
        print(f"Encoder width {dim}, depth {depth}", flush=True)
        cell = replace(
            config, output_dir=directory, encoder_embed_dim=dim, encoder_depth=depth
        )
        run_sweep(cell, seeds, [cell.pretrain_lr])
        runs = pd.read_csv(
            directory / "runs.csv", float_precision="round_trip", dtype={"pair_id": str}
        )
        runs.insert(0, "encoder_depth", depth)
        runs.insert(0, "encoder_embed_dim", dim)
        cells.append(runs)

    runs = pd.concat(cells, ignore_index=True)
    summary = summarize_grid(runs)
    runs.to_csv(root / "runs.csv", index=False)
    summary.to_csv(root / "summary.csv", index=False)
    print(summary.to_string(index=False))


def summarize_grid(runs):
    """Check that every architecture used the same split, LR and set of seeds."""
    keys = ["encoder_embed_dim", "encoder_depth"]
    if not (runs["split"] == "validation").all() or runs["pretrain_lr"].nunique() != 1:
        raise ValueError("Expected one validation split and one learning rate")
    if (
        "pair_id" not in runs
        or runs["pair_id"].isna().any()
        or runs["pair_id"].nunique() != 1
    ):
        raise ValueError("Expected one shared validation pair_id across all runs")
    if (runs[["preprocessor_hash", "train_rows", "rows"]].nunique() != 1).any():
        raise ValueError("Prepared data changed during the sweep")
    counts = runs.groupby(keys + ["seed"]).size()
    expected = runs[keys + ["seed"]].nunique().prod()
    if len(counts) != expected or not counts.eq(1).all():
        raise ValueError("Expected one run per width, depth and seed")
    return (
        runs.groupby(keys, as_index=False)
        .agg(
            n_seeds=("seed", "size"),
            mae_mean=("mae", "mean"),
            mae_sd=("mae", "std"),
            rmse_mean=("rmse", "mean"),
            rmse_sd=("rmse", "std"),
        )
        .sort_values("mae_mean")
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory")
    parser.add_argument("--dims", type=int, nargs="+", default=[24, 48, 96])
    parser.add_argument("--depths", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--pretrain-lr", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--pretrain-epochs", type=int, default=3)
    parser.add_argument("--finetune-epochs", type=int, default=8)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    config = ArchitectureConfig(
        output_dir=args.output_dir,
        prepared_dir=args.prepared_dir,
        device=args.device,
        batch_size=args.batch_size,
        pretrain_epochs=args.pretrain_epochs,
        pretrain_lr=args.pretrain_lr,
        finetune_epochs=args.finetune_epochs,
        log_collapse_every=8,
    )
    run_grid(config, args.dims, args.depths, args.seeds)


if __name__ == "__main__":
    main()
