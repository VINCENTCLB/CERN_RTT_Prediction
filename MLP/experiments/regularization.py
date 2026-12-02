import json
import csv
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from MLP.model import MLP


DATA = Path("data/full_mlp")
STATE = json.loads((DATA / "preprocessor.json").read_text())
SIZES = [len(STATE["vocabularies"][name]) + 2 for name in STATE["category_columns"]]
torch.set_num_threads(2)


def sample(split, count, seed):
    features = pq.ParquetFile(DATA / f"{split}_features.parquet")
    targets = pq.ParquetFile(DATA / f"{split}_targets.parquet")
    rng = np.random.default_rng(seed)
    groups = rng.choice(features.num_row_groups, size=min(24, features.num_row_groups), replace=False)
    parts = []
    for group in groups:
        feature = features.read_row_group(int(group))
        target = targets.read_row_group(int(group))
        ids = feature.column("row_id").to_numpy()
        if not np.array_equal(ids, target.column("row_id").to_numpy()):
            raise ValueError("Row IDs differ")
        take = rng.choice(len(ids), size=min(count // len(groups) + 1, len(ids)), replace=False)
        numbers = feature.column("x_num").combine_chunks().values.to_numpy().reshape(-1, 8)
        categories = feature.column("x_cat").combine_chunks().values.to_numpy().reshape(-1, 15)
        labels = target.column("y").to_numpy()
        parts.append((numbers[take], categories[take], labels[take]))
    features.close()
    targets.close()
    return tuple(np.concatenate([part[index] for part in parts])[:count] for index in range(3))


def score(model, data):
    predictions = []
    for start in range(0, len(data[2]), 8192):
        stop = start + 8192
        numbers = torch.from_numpy(data[0][start:stop].copy())
        categories = torch.from_numpy(data[1][start:stop].copy())
        predictions.append(model.predict_batch(numbers, categories))
    error = np.concatenate(predictions) - data[2]
    return float(np.abs(error).mean()), float(np.sqrt(np.square(error).mean()))


def run(name, dropout, weight_decay, train, validation, writer):
    torch.manual_seed(42)
    model = MLP(8, SIZES, loss="mae", dropout=dropout,
                weight_decay=weight_decay)
    model.center = STATE["target_center"]
    model.scale = STATE["target_scale"]
    train_numbers = torch.from_numpy(train[0].copy())
    train_categories = torch.from_numpy(train[1].copy())
    best = None
    generator = torch.Generator().manual_seed(42)
    for epoch in range(12):
        for ids in torch.randperm(len(train[2]), generator=generator).split(4096):
            model.train_batch(train_numbers[ids], train_categories[ids], train[2][ids])
        train_mae, _ = score(model, train)
        mae, rmse = score(model, validation)
        writer.writerow([name, epoch + 1, train_mae, mae, rmse])
        if best is None or mae < best[1]:
            best = (epoch + 1, mae, rmse)
        print(name, epoch + 1, round(train_mae, 4), round(mae, 4), flush=True)
    print("best", name, best, flush=True)


train = sample("train", 300000, 42)
validation = sample("validation", 100000, 43)
print("sample",len(train[2]),len(validation[2]), flush=True)
print("zero",np.abs(validation[2]).mean(),np.sqrt(np.square(validation[2]).mean()),flush=True)
trials = [
    ("none", 0.0, 0.0),
    ("dropout_0.1", 0.1, 0.0),
    ("dropout_0.3", 0.3, 0.0),
    ("decay_0.0001", 0.0, 0.0001),
    ("decay_0.001", 0.0, 0.001),
    ("dropout_0.1_decay_0.0001", 0.1, 0.0001),
]
with Path("data/regularization_trials.csv").open("w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["trial", "epoch", "train_mae", "validation_mae", "validation_rmse"])
    for name, dropout, weight_decay in trials:
        run(name, dropout, weight_decay, train, validation, writer)
        file.flush()
