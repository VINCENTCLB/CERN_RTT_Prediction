"""Compare six MLP settings with IPv4 /16 and IPv6 /24 prefixes."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from MLP.experiments.sample import SampleExperiment, plot_curves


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

    experiment = SampleExperiment(args.sample_dir, args.preprocessor_dir,
                                  args.model_seed, args.epochs)
    experiment.set_prefixes(16, 24)
    args.output_dir.mkdir(parents=True)
    rows = []
    best = {}
    for name, dropout, weight_decay in TRIALS:
        history, best[name] = experiment.run(name, dropout, weight_decay)
        rows.extend({"trial": name, **row} for row in history)

    with (args.output_dir / "regularization_trials.csv").open(
            "x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary = {"train_rows": len(experiment.train_labels),
               "validation_rows": len(experiment.validation_labels),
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
