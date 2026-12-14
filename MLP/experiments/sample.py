import ipaddress

import numpy as np
import pandas as pd
import torch

from MLP.model import MLP
from processing.preprocessor import FullPreprocessor, parse_flow_starts
from processing.ip_addresses import IpPrefixes


def score(model, numbers, categories, labels):
    absolute = squared = 0.0
    for start in range(0, len(labels), 8192):
        end = start + 8192
        error = model.predict_batch(numbers[start:end], categories[start:end]) - labels[start:end]
        absolute += np.abs(error).sum()
        squared += np.square(error).sum()
    return float(absolute / len(labels)), float(np.sqrt(squared / len(labels)))


def plot_curves(rows, path, title_prefix="Sample"):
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
    frame = pd.read_parquet(path)
    start = parse_flow_starts(frame["flow_start"])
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


class SampleExperiment:
    def __init__(self, sample_dir, preprocessor_dir, model_seed, epochs):
        self.preprocessor = FullPreprocessor.load(preprocessor_dir / "preprocessor.json")
        (self.train_frame, train_numbers, self.train_base_categories,
         self.train_labels) = load_split(sample_dir / "train.parquet", self.preprocessor)
        (self.validation_frame, validation_numbers, self.validation_base_categories,
         self.validation_labels) = load_split(sample_dir / "validation.parquet", self.preprocessor)
        self.train_numbers = torch.from_numpy(train_numbers.copy())
        self.validation_numbers = torch.from_numpy(validation_numbers.copy())
        self.other_sizes = [len(self.preprocessor.vocabularies[name]) + 2
                            for name in self.preprocessor.category_columns[2:]]
        self.model_seed = model_seed
        self.epochs = epochs
        torch.set_num_threads(2)

    def set_prefixes(self, ipv4, ipv6):
        train_prefixes, validation_prefixes, prefix_sizes = encode_prefixes(
            self.train_frame, self.validation_frame, ipv4, ipv6)
        self.train_categories = torch.from_numpy(np.column_stack(
            (*train_prefixes, self.train_base_categories[:, 2:])).astype(np.int64))
        self.validation_categories = torch.from_numpy(np.column_stack(
            (*validation_prefixes, self.validation_base_categories[:, 2:])).astype(np.int64))
        self.category_sizes = prefix_sizes + self.other_sizes

    def run(self, name, dropout=0.0, weight_decay=0.0):
        torch.manual_seed(self.model_seed)
        model = MLP(len(self.preprocessor.numeric_columns), self.category_sizes,
                    loss="mae", dropout=dropout, weight_decay=weight_decay)
        model.center = self.preprocessor.target_center
        model.scale = self.preprocessor.target_scale
        generator = torch.Generator().manual_seed(self.model_seed)
        rows = []
        best = None
        for epoch in range(1, self.epochs + 1):
            for indices in torch.randperm(len(self.train_labels), generator=generator).split(4096):
                model.train_batch(self.train_numbers[indices], self.train_categories[indices],
                                  self.train_labels[indices])
            train_mae, _ = score(model, self.train_numbers, self.train_categories, self.train_labels)
            validation_mae, validation_rmse = score(
                model, self.validation_numbers, self.validation_categories, self.validation_labels)
            rows.append({"epoch": epoch, "train_mae": train_mae,
                         "validation_mae": validation_mae, "validation_rmse": validation_rmse})
            if best is None or validation_mae < best["validation_mae"]:
                best = {"epoch": epoch, "validation_mae": validation_mae,
                        "validation_rmse": validation_rmse}
            print(name, epoch, round(train_mae, 4), round(validation_mae, 4), flush=True)
        return rows, best
