"""Compare six MLP settings with IPv4 /16 and IPv6 /24 prefixes."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from MLP.experiments.prefix_ablation import encode_prefixes, load_split, plot_curves, score
from MLP.model import MLP
from MLP.preprocessor import FullPreprocessor


TRIALS = (
    ("none", 0.0, 0.0),
    ("dropout_0.1", 0.1, 0.0),
    ("dropout_0.3", 0.3, 0.0),
    ("decay_0.0001", 0.0, 0.0001),
    ("decay_0.001", 0.0, 0.001),
    ("dropout_0.1_decay_0.0001", 0.1, 0.0001),
)


def aggregate_seeds(run_dir):
    """Average the results from three model seeds and save the mean curves."""
    seeds = (42, 43, 44)
    histories = []
    summaries = []
    for seed in seeds:
        path = run_dir / f"seed_{seed}"
        summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
        if (summary["model_seed"] != seed or summary["ipv4_prefix"] != 16
                or summary["ipv6_prefix"] != 24
                or set(summary["best"]) != {name for name, _, _ in TRIALS}):
            raise ValueError(f"Unexpected settings in {path}")
        summaries.append(summary)
        history = pd.read_csv(path / "regularization_trials.csv")
        expected = {(name, epoch) for name, _, _ in TRIALS
                    for epoch in range(1, summary["epochs"] + 1)}
        if set(zip(history["trial"], history["epoch"])) != expected or len(history) != len(expected):
            raise ValueError(f"Incomplete history in {path}")
        histories.append(history)
    if any((item["train_rows"], item["validation_rows"], item["epochs"])
           != (summaries[0]["train_rows"], summaries[0]["validation_rows"],
               summaries[0]["epochs"]) for item in summaries[1:]):
        raise ValueError("Seed runs use different sample sizes or epoch counts")
    means = pd.concat(histories).groupby(["trial", "epoch"], sort=False)[
        ["train_mae", "validation_mae", "validation_rmse"]].mean().reset_index()
    means.to_csv(run_dir / "three_seed_history.csv", index=False)
    results = {name: {
        "best_validation_mae_by_seed": [item["best"][name]["validation_mae"]
                                        for item in summaries],
        "mean_best_validation_mae": float(np.mean([
            item["best"][name]["validation_mae"] for item in summaries])),
    } for name, _, _ in TRIALS}
    summary = {"seeds": list(seeds), "train_rows": summaries[0]["train_rows"],
               "validation_rows": summaries[0]["validation_rows"],
               "ipv4_prefix": 16, "ipv6_prefix": 24, "results": results}
    (run_dir / "three_seed_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    plot_curves([{**row, "variant": row["trial"]}
                 for row in means.to_dict("records")],
                run_dir / "regularization_trials.png", title_prefix="Three-seed mean")
    return summary


def main():
    """Train regularization settings or average three completed runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-dir", type=Path)
    parser.add_argument("--preprocessor-dir", type=Path, default=Path("data/full_mlp_16_24"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--aggregate-dir", type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--model-seed", type=int, default=42)
    args = parser.parse_args()
    if args.aggregate_dir:
        print(json.dumps(aggregate_seeds(args.aggregate_dir), indent=2))
        return
    if not args.sample_dir or not args.output_dir:
        parser.error("Training requires --sample-dir and --output-dir")
    if args.epochs < 1:
        parser.error("Epochs must be positive")
    if args.output_dir.exists():
        parser.error("Choose a new output directory")

    preprocessor = FullPreprocessor.load(args.preprocessor_dir / "preprocessor.json")
    train = load_split(args.sample_dir / "train.parquet", preprocessor)
    validation = load_split(args.sample_dir / "validation.parquet", preprocessor)
    train_prefixes, validation_prefixes, prefix_sizes = encode_prefixes(
        train[0], validation[0], 16, 24)
    train_numbers = torch.from_numpy(train[1].copy())
    validation_numbers = torch.from_numpy(validation[1].copy())
    train_categories = torch.from_numpy(np.column_stack(
        (*train_prefixes, train[2][:, 2:])).astype(np.int64))
    validation_categories = torch.from_numpy(np.column_stack(
        (*validation_prefixes, validation[2][:, 2:])).astype(np.int64))
    other_sizes = [len(preprocessor.vocabularies[name]) + 2
                   for name in preprocessor.category_columns[2:]]
    torch.set_num_threads(2)
    args.output_dir.mkdir(parents=True)
    rows = []
    best = {}
    for name, dropout, weight_decay in TRIALS:
        torch.manual_seed(args.model_seed)
        model = MLP(8, prefix_sizes + other_sizes, loss="mae", dropout=dropout,
                    weight_decay=weight_decay)
        model.center = preprocessor.target_center
        model.scale = preprocessor.target_scale
        generator = torch.Generator().manual_seed(args.model_seed)
        for epoch in range(1, args.epochs + 1):
            for indices in torch.randperm(len(train[3]), generator=generator).split(4096):
                model.train_batch(train_numbers[indices], train_categories[indices],
                                  train[3][indices])
            train_mae, _ = score(model, train_numbers, train_categories, train[3])
            validation_mae, validation_rmse = score(
                model, validation_numbers, validation_categories, validation[3])
            rows.append({"trial": name, "epoch": epoch, "train_mae": train_mae,
                         "validation_mae": validation_mae,
                         "validation_rmse": validation_rmse})
            if name not in best or validation_mae < best[name]["validation_mae"]:
                best[name] = {"epoch": epoch, "validation_mae": validation_mae,
                              "validation_rmse": validation_rmse}
            print(name, epoch, round(train_mae, 4), round(validation_mae, 4), flush=True)

    with (args.output_dir / "regularization_trials.csv").open(
            "x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary = {"train_rows": len(train[3]), "validation_rows": len(validation[3]),
               "ipv4_prefix": 16, "ipv6_prefix": 24, "model_seed": args.model_seed,
               "loss": "mae", "optimizer": "Adam", "learning_rate": 0.001,
               "batch_size": 4096, "epochs": args.epochs, "best": best}
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    plot_curves([{**row, "variant": row["trial"]} for row in rows],
                args.output_dir / "regularization_trials.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
