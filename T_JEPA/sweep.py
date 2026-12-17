"""Compare T-JEPA pretraining rates across seeds on one fixed validation split."""

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from processing.prepared_files import check_labeled_pair
from T_JEPA.config import JepaExperimentConfig
from T_JEPA.run_JEPA import JepaPipelineRunner


def check_prepared_data(directory):
    if not (directory / "preprocessor.json").is_file():
        raise FileNotFoundError(directory / "preprocessor.json")
    for split in ("train", "validation"):
        features = pq.read_metadata(directory / f"{split}_features.parquet")
        targets = pq.read_metadata(directory / f"{split}_targets.parquet")
        check_labeled_pair(split, features, targets)
        if not features.num_rows:
            raise ValueError(f"Prepared {split} split is empty")


def run_sweep(config, seeds, rates):
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or any(s < 0 or s >= 2**32 for s in seeds)
    ):
        raise ValueError("Use distinct seeds in the range 0 to 2**32 - 1")
    if (
        not rates
        or len(set(rates)) != len(rates)
        or any(not math.isfinite(r) or r <= 0 for r in rates)
    ):
        raise ValueError("Use distinct, positive, finite pretraining learning rates")
    if min(config.batch_size, config.pretrain_epochs, config.finetune_epochs) < 1:
        raise ValueError("Batch size and epoch counts must be positive")

    prepared = config.prepared_dir
    if prepared is not None:
        check_prepared_data(prepared)
    elif config.dataset_dir is None:
        raise ValueError("Provide either a prepared cache or a raw dataset")

    root = config.output_dir
    root.mkdir(parents=True, exist_ok=False)
    config = replace(config, include_test=False)
    # Sample once so changing the model seed cannot change the data.
    if prepared is None:
        prepared = JepaPipelineRunner(replace(config, save_plots=False)).prepare_cache()
        check_prepared_data(prepared)

    rows = []
    for rate in rates:
        rate_dir = root / f"lr-{rate}"
        paired = []
        for seed in seeds:
            run = replace(
                config,
                dataset_dir=None,
                prepared_dir=prepared,
                use_sample_prep=False,
                output_dir=rate_dir / f"seed-{seed}",
                seed=seed,
                pretrain_lr=rate,
            )
            print(f"Running T-JEPA with pretrain_lr={rate}, seed={seed}", flush=True)
            runner = JepaPipelineRunner(run)
            result = runner.run()
            scores = result["validation"]["jepa"]
            if not all(math.isfinite(scores[key]) for key in ("mae", "rmse")):
                raise ValueError(f"Non-finite validation scores in {run.output_dir}")
            row = {
                "seed": seed,
                "split": "validation",
                "pair_id": result["validation_pair_id"],
                "rows": result["rows"]["validation"],
                "preprocessor_hash": runner.preprocessor_hash,
                "mae": scores["mae"],
                "rmse": scores["rmse"],
            }
            paired.append(row)
            rows.append(
                {
                    "pretrain_lr": rate,
                    **row,
                    "train_rows": result["rows"]["train"],
                    "best_epoch": result["best_epoch"],
                    "stopped_epoch": result["stopped_epoch"],
                    "device": str(runner.device),
                }
            )
        (rate_dir / "validation.json").write_text(
            json.dumps(paired, indent=2, allow_nan=False), encoding="utf-8"
        )

    runs = pd.DataFrame(rows)
    runs.to_csv(root / "runs.csv", index=False)
    summary = (
        runs.groupby("pretrain_lr")
        .agg(
            n_seeds=("seed", "size"),
            mae_mean=("mae", "mean"),
            mae_sd=("mae", "std"),
            rmse_mean=("rmse", "mean"),
            rmse_sd=("rmse", "std"),
        )
        .sort_values("mae_mean")
    )
    summary.to_csv(root / "summary.csv")
    print(summary.to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument(
        "--prepared-dir", type=Path, help="Existing prepared Parquet cache"
    )
    data.add_argument(
        "--dataset-dir", type=Path, help="Sample once from the raw dataset"
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument(
        "--pretrain-lrs", type=float, nargs="+", default=[1e-3, 3e-4, 3e-3]
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--pretrain-epochs", type=int, default=3)
    parser.add_argument("--finetune-epochs", type=int, default=8)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument(
        "--plots",
        action="store_true",
        help="Save Vincent's per-run plots (needs matplotlib)",
    )
    args = parser.parse_args()
    config = JepaExperimentConfig(
        output_dir=args.output_dir,
        prepared_dir=args.prepared_dir,
        dataset_dir=args.dataset_dir,
        device=args.device,
        batch_size=args.batch_size,
        pretrain_epochs=args.pretrain_epochs,
        finetune_epochs=args.finetune_epochs,
        save_plots=args.plots,
        log_collapse_every=8,
    )
    run_sweep(config, args.seeds, args.pretrain_lrs)


if __name__ == "__main__":
    main()
