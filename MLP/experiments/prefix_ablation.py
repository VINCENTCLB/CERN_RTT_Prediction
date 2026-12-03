"""Train the MLP with selected IP prefix pairs on one sample."""

import argparse
import ipaddress
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from MLP.model import MLP
from MLP.preprocessor import FullPreprocessor
from processing.ip_addresses import IpPrefixes


PREFIX_PAIRS = ((8, 24), (16, 24), (24, 24), (16, 32),
                (16, 48), (24, 48), (32, 64))


def score(model, numbers, categories, labels):
    """Calculate MAE and RMSE for one model and data split."""
    absolute = squared = 0.0
    for start in range(0, len(labels), 8192):
        end = start + 8192
        error = model.predict_batch(numbers[start:end], categories[start:end]) - labels[start:end]
        absolute += np.abs(error).sum()
        squared += np.square(error).sum()
    return float(absolute / len(labels)), float(np.sqrt(squared / len(labels)))


def plot_curves(rows, path, title_prefix="Sample"):
    """Save train and validation MAE curves for all tested settings."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(15, 5))
    names = list(dict.fromkeys(row["variant"] for row in rows))
    for name in names:
        trial = [row for row in rows if row["variant"] == name]
        epochs = [row["epoch"] for row in trial]
        axes[0].plot(epochs, [row["train_mae"] for row in trial], label=name)
        axes[1].plot(epochs, [row["validation_mae"] for row in trial], label=name)
    for axis, split in zip(axes, ("train", "validation")):
        axis.set(title=f"{title_prefix} {split} MAE", xlabel="Epoch",
                 ylabel="MAE (source RTT units)")
        axis.grid(alpha=0.3)
    axes[1].legend(loc="center left", bbox_to_anchor=(1, 0.5))
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def load_split(path, preprocessor):
    """Read sample flows and change them into model inputs and targets."""
    frame = pd.read_parquet(path)
    start = pd.to_datetime(frame["flow_start"], utc=True)
    frame["hour_utc"] = start.dt.hour
    frame["day_of_week_utc"] = (start.dt.dayofweek + 1) % 7
    addresses = pd.unique(pd.concat((frame["meta.src_ip"], frame["meta.dst_ip"])))
    lookup = IpPrefixes().table([address for address in addresses if pd.notna(address)])
    lookup = lookup.set_index("ip")
    for side in ("src", "dst"):
        frame[f"{side}_prefix"] = frame[f"meta.{side}_ip"].map(lookup["prefix"])
    numbers, categories = preprocessor.transform(frame)
    return frame, numbers, categories, frame["delta_rtt"].to_numpy(dtype=np.float64)


def encode_prefixes(train_frame, validation_frame, ipv4, ipv6):
    """Give IP prefixes category IDs from training rows only."""
    train_ids = []
    validation_ids = []
    sizes = []
    for side in ("src", "dst"):
        column = f"meta.{side}_ip"
        addresses = pd.unique(pd.concat((train_frame[column], validation_frame[column])))
        lookup = {}
        for address in addresses:
            if pd.notna(address):
                version = ipaddress.ip_address(address).version
                length = ipv4 if version == 4 else ipv6
                lookup[address] = str(ipaddress.ip_network(f"{address}/{length}", strict=False))
        train_values = train_frame[column].map(lookup)
        validation_values = validation_frame[column].map(lookup)
        vocabulary = {value: index for index, value in
                      enumerate(sorted(train_values.dropna().unique()), start=2)}
        for values, output in ((train_values, train_ids),
                               (validation_values, validation_ids)):
            ids = values.map(vocabulary).fillna(1).to_numpy(dtype=np.int64)
            ids[values.isna().to_numpy()] = 0
            output.append(ids)
        sizes.append(len(vocabulary) + 2)
    return train_ids, validation_ids, sizes


def main():
    """Train and compare the selected IP prefix pairs on one sample."""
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
    preprocessor = FullPreprocessor.load(args.preprocessor_dir / "preprocessor.json")
    train = load_split(args.sample_dir / "train.parquet", preprocessor)
    validation = load_split(args.sample_dir / "validation.parquet", preprocessor)
    train_numbers = torch.from_numpy(train[1].copy())
    validation_numbers = torch.from_numpy(validation[1].copy())
    other_columns = preprocessor.category_columns[2:]
    other_sizes = [len(preprocessor.vocabularies[name]) + 2 for name in other_columns]
    torch.set_num_threads(2)
    args.output_dir.mkdir(parents=True)
    rows = []
    best = {}
    for ipv4, ipv6 in PREFIX_PAIRS:
        name = f"ipv4_{ipv4}_ipv6_{ipv6}"
        train_prefixes, validation_prefixes, prefix_sizes = encode_prefixes(
            train[0], validation[0], ipv4, ipv6)
        train_categories = torch.from_numpy(np.column_stack(
            (*train_prefixes, train[2][:, 2:])).astype(np.int64))
        validation_categories = torch.from_numpy(np.column_stack(
            (*validation_prefixes, validation[2][:, 2:])).astype(np.int64))
        torch.manual_seed(args.model_seed)
        model = MLP(8, prefix_sizes + other_sizes, loss="mae", weight_decay=0.0001)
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
            row = {"variant": name, "epoch": epoch, "train_mae": train_mae,
                   "validation_mae": validation_mae, "validation_rmse": validation_rmse}
            rows.append(row)
            if name not in best or validation_mae < best[name]["validation_mae"]:
                best[name] = {"epoch": epoch, "validation_mae": validation_mae,
                              "validation_rmse": validation_rmse}
            print(name, epoch, round(train_mae, 4), round(validation_mae, 4), flush=True)
    import csv
    with (args.output_dir / "history.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary = {"train_rows": len(train[3]), "validation_rows": len(validation[3]),
               "prefix_pairs": [list(pair) for pair in PREFIX_PAIRS],
               "model_seed": args.model_seed, "loss": "mae", "optimizer": "Adam",
               "learning_rate": 0.001, "weight_decay": 0.0001, "epochs": args.epochs,
               "best": best}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_curves(rows, args.output_dir / "curves.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
