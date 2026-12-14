"""Fit a frozen-encoder RTT probe, or evaluate a saved model on a later split."""

import argparse
import hashlib
import json
import math
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from autoencoder.model import MaskedAutoencoder
from MLP.batches import LabeledBatches
from processing.preprocessor import FullPreprocessor
from processing.training import FrozenBatches, progress


def _load(data_dir, checkpoint, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    metadata = data_dir / "preprocessor.json"
    if hashlib.sha256(metadata.read_bytes()).hexdigest() != state["preprocessor_hash"]:
        raise ValueError("Checkpoint and preprocessing metadata do not match")
    prep = FullPreprocessor.load(metadata)
    if not math.isfinite(prep.target_center) or not 0 < prep.target_scale < math.inf:
        raise ValueError("Invalid training target scale")
    model = MaskedAutoencoder(**state["model_kwargs"])
    model.load_state_dict(state["model"])
    model.requires_grad_(False).eval().to(device)
    return state, prep, model


def _head(embed_dim, width):
    return nn.Sequential(nn.Linear(embed_dim, width), nn.GELU(), nn.Linear(width, 1))


def _open(data_dir, prep, split):
    reader = LabeledBatches(
        data_dir, split, len(prep.numeric_columns), prep.category_sizes()
    )
    if not reader.count:
        reader.close()
        raise ValueError(f"Empty {split} split")
    return closing(reader)


@torch.no_grad()
def _embedding(model, numbers, categories, device):
    if categories is None:
        return numbers.to(device)  # Already pooled by FrozenBatches.
    return model.encode(numbers.to(device), categories.to(device))


@torch.no_grad()
def _score(data, model, head, prep, batch_size, device):
    head.eval()
    absolute = squared = 0.0
    for numbers, categories, labels in progress(
        data.batches(batch_size), data.count, "AE scoring"
    ):
        embedding = _embedding(model, numbers, categories, device)
        scaled = head(embedding).squeeze(-1).cpu().numpy().astype(np.float64)
        errors = scaled * prep.target_scale + prep.target_center - labels
        absolute += float(np.abs(errors).sum())
        squared += float(np.square(errors).sum())
    if not math.isfinite(squared):
        raise ValueError("Non-finite RTT errors")
    return {
        "mae": absolute / data.count,
        "rmse": math.sqrt(squared / data.count),
        "rows": data.count,
    }


def train(
    data_dir, pretrained, output_dir, config, seed, device, *, cache_embeddings=False
):
    """Select the best probe by validation MAE in original delta-RTT units."""
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    for key in ("batch_size", "epochs", "hidden_width", "patience"):
        if not isinstance(config[key], int) or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if not 0 < config["lr"] < math.inf or not 0 <= config["weight_decay"] < math.inf:
        raise ValueError("Invalid learning rate or weight decay")
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise ValueError("Choose an empty probe output directory")
    state, prep, model = _load(data_dir, pretrained, device)
    if state["seed"] != seed:
        raise ValueError("Use the same seed for pretraining and probing")
    torch.manual_seed(seed)
    head = _head(state["model_kwargs"]["embed_dim"], config["hidden_width"]).to(device)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )
    best = None
    batch_size = config["batch_size"]
    history = []
    with (
        _open(data_dir, prep, "train") as training,
        _open(data_dir, prep, "validation") as validation,
    ):
        if cache_embeddings:

            def encode(numbers, categories):
                return model.encode(numbers.to(device), categories.to(device))

            training = FrozenBatches(training, encode, "train")
            validation = FrozenBatches(validation, encode, "validation")
        for epoch in range(1, config["epochs"] + 1):
            head.train()
            batches = training.batches(batch_size, shuffle=True, seed=seed + epoch)
            for numbers, categories, labels in progress(
                batches, training.count, f"AE probe epoch {epoch}"
            ):
                embedding = _embedding(model, numbers, categories, device)
                target = (labels - prep.target_center) / prep.target_scale
                target = torch.as_tensor(target, dtype=torch.float32, device=device)
                loss = nn.functional.l1_loss(head(embedding).squeeze(-1), target)
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite probe loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            metrics = _score(validation, model, head, prep, batch_size, device)
            print(
                f"AE probe epoch {epoch} | validation MAE {metrics['mae']:.5f}",
                flush=True,
            )
            history.append({"epoch": epoch, **metrics})
            if best is None or metrics["mae"] < best["mae"]:
                best = {
                    **metrics,
                    "seed": seed,
                    "best_epoch": epoch,
                    "split": "validation",
                    "pair_id": validation.pair_id,
                    "preprocessor_hash": state["preprocessor_hash"],
                }
                checkpoint = {
                    k: state[k]
                    for k in ("model", "model_kwargs", "preprocessor_hash", "seed")
                }
                checkpoint.update(
                    head=head.state_dict(), config=config, best_epoch=epoch
                )
                temporary = output_dir / "best.pt.tmp"
                torch.save(checkpoint, temporary)
                temporary.replace(output_dir / "best.pt")
            elif epoch - best["best_epoch"] >= config["patience"]:
                break

    result = {**best, "history": history}
    (output_dir / "metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result


def evaluate(data_dir, checkpoint, split, device):
    """Read just the requested split using the selected frozen encoder and head."""
    if split not in ("validation", "test"):
        raise ValueError("Expected validation or test")
    data_dir = Path(data_dir)
    state, prep, model = _load(data_dir, checkpoint, device)
    config = state["config"]
    head = _head(state["model_kwargs"]["embed_dim"], config["hidden_width"]).to(device)
    head.load_state_dict(state["head"])
    with _open(data_dir, prep, split) as data:
        metrics = _score(data, model, head, prep, config["batch_size"], device)
        pair_id = data.pair_id
    return {
        **metrics,
        "seed": state["seed"],
        "split": split,
        "pair_id": pair_id,
        "best_epoch": state["best_epoch"],
        "preprocessor_hash": state["preprocessor_hash"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    score = commands.add_parser("evaluate")
    for command in (fit, score):
        command.add_argument("--data-dir", type=Path, required=True)
        command.add_argument("--device", default="cpu")
    fit.add_argument("--config", type=Path, required=True)
    fit.add_argument("--seed", type=int, required=True)
    fit.add_argument("--pretrained", type=Path, required=True)
    fit.add_argument("--output-dir", type=Path, required=True)
    fit.add_argument(
        "--cache-embeddings",
        action="store_true",
        help="Cache train and validation encodings in RAM",
    )
    score.add_argument("--checkpoint", type=Path, required=True)
    score.add_argument("--split", choices=("validation", "test"), required=True)
    score.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "train":
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        result = train(
            args.data_dir,
            args.pretrained,
            args.output_dir,
            config,
            args.seed,
            args.device,
            cache_embeddings=args.cache_embeddings,
        )
    else:
        result = evaluate(args.data_dir, args.checkpoint, args.split, args.device)
        if args.output:
            args.output.parent.mkdir(exist_ok=True, parents=True)
            with args.output.open("x", encoding="utf-8") as stream:
                json.dump(result, stream, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
