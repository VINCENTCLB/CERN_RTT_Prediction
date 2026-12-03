"""Train the MLP with selected IP prefix pairs on one sample."""

import argparse
import csv
import json
from pathlib import Path

from MLP.experiments.sample import SampleExperiment, plot_curves


PREFIX_PAIRS = ((8, 24), (16, 24), (24, 24), (16, 32),
                (16, 48), (24, 48), (32, 64))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-dir", type=Path, required=True)
    parser.add_argument("--preprocessor-dir", type=Path, default=Path("data/full_mlp_16_24"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--model-seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Epochs must be positive")
    if args.output_dir.exists():
        parser.error("Choose a new output directory")

    experiment = SampleExperiment(args.sample_dir, args.preprocessor_dir,
                                  args.model_seed, args.epochs)
    args.output_dir.mkdir(parents=True)
    rows = []
    best = {}
    for ipv4, ipv6 in PREFIX_PAIRS:
        name = f"ipv4_{ipv4}_ipv6_{ipv6}"
        experiment.set_prefixes(ipv4, ipv6)
        history, best[name] = experiment.run(name, weight_decay=0.0001)
        rows.extend({"variant": name, **row} for row in history)

    with (args.output_dir / "history.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary = {"train_rows": len(experiment.train_labels),
               "validation_rows": len(experiment.validation_labels),
               "prefix_pairs": [list(pair) for pair in PREFIX_PAIRS],
               "model_seed": args.model_seed, "loss": "mae", "optimizer": "Adam",
               "learning_rate": 0.001, "weight_decay": 0.0001, "epochs": args.epochs,
               "best": best}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_curves(rows, args.output_dir / "curves.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
