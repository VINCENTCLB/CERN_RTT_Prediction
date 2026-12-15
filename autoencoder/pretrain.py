"""Pretrain on the feature-only files produced by shared data preparation."""

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
import torch
import yaml

from autoencoder.model import MaskedAutoencoder
from processing.feature_batches import read_features
from processing.prepared_files import check_split
from processing.preprocessor import FullPreprocessor
from processing.training import progress, restore_pretraining, save_pretraining


def reconstruction_epoch(model, path, config, kwargs, device, optimizer=None):
    model.train(optimizer is not None)
    total = torch.zeros((), device=device)
    count = 0
    batches = read_features(
        path, config["batch_size"], kwargs["num_numeric"], kwargs["category_sizes"]
    )
    for _, x_num, x_cat in progress(
        batches, pq.read_metadata(path).num_rows, path.stem
    ):
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        loss = model(x_num.to(device), x_cat.to(device), config["mask_ratio"])
        if not torch.isfinite(loss):
            raise ValueError(f"Non-finite reconstruction loss in {path.name}")
        if optimizer is not None:
            loss.backward()
            optimizer.step()
        total += loss.detach() * len(x_num)
        count += len(x_num)
    if count == 0:
        raise ValueError(f"No rows in {path}")
    return total.item() / count


def train(data_dir, output_dir, config, seed, device, *, resume=False):
    torch.manual_seed(seed)
    if config["epochs"] < 1 or config["batch_size"] < 1:
        raise ValueError("epochs and batch_size must be positive")
    if config["embed_dim"] % config["num_heads"]:
        raise ValueError("embed_dim must be divisible by num_heads")
    pair_ids = []
    for split in ("train", "validation"):
        metadata = pq.read_metadata(data_dir / f"{split}_features.parquet")
        check_split(split, metadata)
        pair_ids.append(metadata.metadata.get(b"pair_id"))
    state = data_dir / "preprocessor.json"
    prep = FullPreprocessor.load(state)
    kwargs = {k: config[k] for k in ("embed_dim", "num_heads", "depth", "hidden_width")}
    kwargs.update(
        category_sizes=prep.category_sizes(), num_numeric=len(prep.numeric_columns)
    )
    model = MaskedAutoencoder(**kwargs).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    last = output_dir / "last.pt"
    if any(output_dir.iterdir()) and not (resume and last.is_file()):
        raise FileExistsError(f"Choose an empty output directory: {output_dir}")
    settings = {
        "config": config,
        "seed": seed,
        "device": torch.device(device).type,
        "pair_ids": pair_ids,
        "preprocessor_hash": hashlib.sha256(state.read_bytes()).hexdigest(),
    }
    history = (
        restore_pretraining(last, model, optimizer, settings)
        if resume and last.is_file()
        else []
    )

    def publish_best():
        checkpoint = {
            "model": model.state_dict(),
            "model_kwargs": kwargs,
            "config": config,
            "preprocessor_hash": settings["preprocessor_hash"],
            "seed": seed,
            "epoch": len(history),
            "validation_loss": history[-1]["validation_loss"],
        }
        temporary = output_dir / "best.tmp"
        torch.save(checkpoint, temporary)
        temporary.replace(output_dir / "best.pt")

    best = min(history, key=lambda row: row["validation_loss"], default=None)
    if best is not None:
        if best["epoch"] == len(history):
            publish_best()  # Recover an interruption between last.pt and best.pt.
        elif not (output_dir / "best.pt").exists():
            raise ValueError("Missing earlier best.pt for pretraining")
    for epoch in range(len(history) + 1, config["epochs"] + 1):
        print(f"AE pretraining epoch {epoch}/{config['epochs']}", flush=True)
        training = reconstruction_epoch(
            model,
            data_dir / "train_features.parquet",
            config,
            kwargs,
            device,
            optimizer,
        )
        # Use the same validation masks each epoch without resetting the training stream.
        devices = (
            [torch.cuda.current_device()] if torch.device(device).type == "cuda" else []
        )
        with torch.no_grad(), torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed + 1)
            validation = reconstruction_epoch(
                model, data_dir / "validation_features.parquet", config, kwargs, device
            )
        history.append(
            {"epoch": epoch, "train_loss": training, "validation_loss": validation}
        )
        print(
            f"epoch {epoch} | reconstruction train {training:.5f} val {validation:.5f}",
            flush=True,
        )
        save_pretraining(last, model, optimizer, history, settings)
        if best is None or validation < best["validation_loss"]:
            best = history[-1]
            publish_best()
    (output_dir / "history.json").write_text(json.dumps(history, indent=2))
    return output_dir / "best.pt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/ae_pretrain.yaml"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--batch-size", type=int, help="Override the configured batch size"
    )
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size
    train(
        args.data_dir,
        args.output_dir,
        config,
        args.seed,
        args.device,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
