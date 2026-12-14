"""Train and evaluate the full supervised MLP baseline."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from MLP.batches import LabeledBatches
from MLP.model import MLP
from processing.preprocessor import FullPreprocessor


class FullMlpRun:
    def __init__(
        self,
        data_dir,
        output_dir,
        epochs=8,
        batch_size=4096,
        seed=42,
        loss="huber",
        dropout=0.0,
        weight_decay=0.0,
        patience=3,
        embedding_dim=8,
        hidden_width=32,
        learning_rate=0.001,
        device="cpu",
    ):
        """Load prepared data and set up the model for a full run."""
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.loss = loss
        self.dropout = dropout
        self.weight_decay = weight_decay
        self.embedding_dim = embedding_dim
        self.hidden_width = hidden_width
        self.learning_rate = learning_rate
        self.device = torch.device(device)

        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available; use --device cpu")

        if patience < 0:
            raise ValueError("Patience must be nonnegative")

        self.patience = patience
        self.preprocessor = FullPreprocessor.load(data_dir / "preprocessor.json")
        self.preprocessor_hash = hashlib.sha256(
            (data_dir / "preprocessor.json").read_bytes()
        ).hexdigest()
        prepared_counts = json.loads(
            (data_dir / "preparation.json").read_text(encoding="utf-8")
        )["counts"]
        self.splits = {}
        for split in ("train", "validation"):
            self.splits[split] = LabeledBatches(
                data_dir,
                split,
                len(self.preprocessor.numeric_columns),
                self.preprocessor.category_sizes(),
            )
            if self.splits[split].count != prepared_counts[split]:
                raise ValueError(f"Prepared {split} count does not match its metadata")

        torch.manual_seed(seed)
        self.model = MLP(
            len(self.preprocessor.numeric_columns),
            self.preprocessor.category_sizes(),
            loss=loss,
            dropout=dropout,
            weight_decay=weight_decay,
            embedding_dim=embedding_dim,
            hidden_width=hidden_width,
            learning_rate=learning_rate,
            device=self.device,
        )
        self.model.center = self.preprocessor.target_center
        self.model.scale = self.preprocessor.target_scale

    def close(self):
        """Close the prepared data files."""
        for reader in self.splits.values():
            reader.close()

    def evaluate(self, split, writer=None, epoch=None, phase=None, max_batches=None):
        """Calculate MLP and reference errors for one data split."""
        totals = {
            "mlp": [0.0, 0.0],
            "zero_change": [0.0, 0.0],
            "training_median": [0.0, 0.0],
        }
        count = 0
        batches = self.splits[split].batches(
            self.batch_size, shuffle=max_batches is not None, seed=self.seed
        )
        for batch, (numbers, categories, labels) in enumerate(batches, start=1):
            predictions = {
                "mlp": self.model.predict_batch(numbers, categories),
                "zero_change": np.zeros(len(labels)),
                "training_median": np.full(len(labels), self.model.center),
            }
            for name, values in predictions.items():
                error = values - labels
                totals[name][0] += float(np.abs(error).sum())
                totals[name][1] += float(np.square(error).sum())
            count += len(labels)
            if writer is not None:
                absolute = np.abs(predictions["mlp"] - labels)
                writer.writerow(
                    [
                        epoch,
                        phase,
                        batch,
                        len(labels),
                        float(absolute.mean()),
                        float(np.sqrt(np.square(absolute).mean())),
                    ]
                )
            if max_batches is not None and batch >= max_batches:
                break
        results = {}
        for name, (absolute, squared) in totals.items():
            results[name] = {"mae": absolute / count, "rmse": (squared / count) ** 0.5}
        return results

    def checkpoint(self, path, epoch, best_mae, history=None):
        """Save the model and optimizer so training can continue later."""
        state = {
            "epoch": epoch,
            "best_mae": best_mae,
            "seed": self.seed,
            "batch_size": self.batch_size,
            "device_type": self.device.type,
            "loss": self.loss,
            "dropout": self.dropout,
            "weight_decay": self.weight_decay,
            "embedding_dim": self.embedding_dim,
            "hidden_width": self.hidden_width,
            "learning_rate": self.learning_rate,
            "preprocessor_hash": self.preprocessor_hash,
            "model": self.model.model.state_dict(),
            "embeddings": self.model.embeddings.state_dict(),
            "optimizer": self.model.optimizer.state_dict(),
            "torch_rng_state": torch.get_rng_state(),
        }
        if self.device.type == "cuda":
            state["cuda_rng_state"] = torch.cuda.get_rng_state(self.device)
        if history is not None:
            state["history"] = history
        temporary = path.with_suffix(".tmp")
        torch.save(state, temporary)
        temporary.replace(path)

    def restore(self, path, check_resume_settings=False):
        """Load a checkpoint and check that it matches this run."""
        state = torch.load(path, map_location=self.device, weights_only=False)
        if check_resume_settings:
            if "seed" not in state or "batch_size" not in state:
                raise ValueError(
                    "Checkpoint lacks saved seed or batch size; start a new run"
                )
            if "device_type" not in state:
                raise ValueError("Checkpoint lacks saved device type; start a new run")
            if state.get("seed") != self.seed:
                raise ValueError("Checkpoint seed does not match this run")
            if state.get("batch_size") != self.batch_size:
                raise ValueError("Checkpoint batch size does not match this run")
            if state["device_type"] != self.device.type:
                raise ValueError("Checkpoint device does not match this run")
        if state["preprocessor_hash"] != self.preprocessor_hash:
            raise ValueError("Checkpoint preprocessing does not match this data")
        if state.get("loss", "huber") != self.loss:
            raise ValueError("Checkpoint loss does not match this run")
        if (
            state.get("dropout", 0.0) != self.dropout
            or state.get("weight_decay", 0.0) != self.weight_decay
        ):
            raise ValueError("Checkpoint regularization does not match this run")
        if (
            state.get("embedding_dim", 8) != self.embedding_dim
            or state.get("hidden_width", 32) != self.hidden_width
            or state.get("learning_rate", 0.001) != self.learning_rate
        ):
            raise ValueError("Checkpoint model settings do not match this run")
        self.model.model.load_state_dict(state["model"])
        self.model.embeddings.load_state_dict(state["embeddings"])
        self.model.optimizer.load_state_dict(state["optimizer"])
        if "torch_rng_state" in state:
            torch.set_rng_state(state["torch_rng_state"].cpu())
        if self.device.type == "cuda" and "cuda_rng_state" in state:
            torch.cuda.set_rng_state(state["cuda_rng_state"].cpu(), self.device)
        return state["epoch"], state["best_mae"], state.get("history")

    def run(self, resume=False):
        """Train the MLP and select the best epoch by validation MAE."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        last_path = self.output_dir / "last.pt"
        best_path = self.output_dir / "best.pt"
        if (self.output_dir / "results.json").exists():
            raise ValueError("Run already completed; use a new output directory")
        if not resume and (last_path.exists() or best_path.exists()):
            raise ValueError(
                "Output already exists; choose a new directory or use --resume"
            )
        epoch_done = 0
        best_mae = float("inf")
        history_path = self.output_dir / "history.json"
        history = []
        if resume:
            checkpoint_path = last_path if last_path.exists() else best_path
            if last_path.exists() and best_path.exists():
                last_epoch = torch.load(
                    last_path, map_location="cpu", weights_only=False
                )["epoch"]
                best_epoch = torch.load(
                    best_path, map_location="cpu", weights_only=False
                )["epoch"]
                if best_epoch > last_epoch:
                    checkpoint_path = best_path
            epoch_done, best_mae, saved_history = self.restore(
                checkpoint_path, check_resume_settings=True
            )
            if saved_history is not None:
                history = saved_history
            elif history_path.exists():
                history = json.loads(history_path.read_text(encoding="utf-8"))
        if resume and (
            (saved_history is not None and not history)
            or (history and history[-1]["epoch"] != epoch_done)
        ):
            raise ValueError("Checkpoint epoch does not match training history")
        if resume and saved_history is not None:
            history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        best_in_history = float("inf")
        epochs_without_improvement = 0
        for entry in history:
            mae = entry["validation"]["mae"]
            if mae < best_in_history:
                best_in_history = mae
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

        stopped_early = bool(
            self.patience and epochs_without_improvement >= self.patience
        )
        for epoch in range(epoch_done, self.epochs):
            if stopped_early:
                break
            batch_path = self.output_dir / f"batches_epoch_{epoch + 1}.csv"
            train_absolute = 0.0
            train_squared = 0.0
            train_count = 0
            with batch_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(["epoch", "phase", "batch", "rows", "mae", "rmse"])
                for batch, (numbers, categories, labels) in enumerate(
                    self.splits["train"].batches(
                        self.batch_size, shuffle=True, seed=self.seed + epoch
                    ),
                    start=1,
                ):
                    _, batch_mae, batch_rmse = self.model.train_batch(
                        numbers, categories, labels
                    )
                    writer.writerow(
                        [
                            epoch + 1,
                            "train_step",
                            batch,
                            len(labels),
                            batch_mae,
                            batch_rmse,
                        ]
                    )
                    train_absolute += batch_mae * len(labels)
                    train_squared += batch_rmse**2 * len(labels)
                    train_count += len(labels)
                train_eval = self.evaluate(
                    "train", writer, epoch + 1, "train_eval", max_batches=128
                )
                validation = self.evaluate(
                    "validation", writer, epoch + 1, "validation"
                )
            train_step = {
                "mae": train_absolute / train_count,
                "rmse": (train_squared / train_count) ** 0.5,
            }
            mae = validation["mlp"]["mae"]
            improved = mae < best_mae
            if improved:
                best_mae = mae
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            history.append(
                {
                    "epoch": epoch + 1,
                    "train_step": train_step,
                    "train_eval": train_eval["mlp"],
                    "validation": validation["mlp"],
                }
            )
            if improved:
                self.checkpoint(best_path, epoch + 1, best_mae, history)
            self.checkpoint(last_path, epoch + 1, best_mae, history)
            history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
            print("epoch", epoch + 1, "validation_mae", mae)
            if self.patience and epochs_without_improvement >= self.patience:
                stopped_early = True
                break

        best_epoch, _, _ = self.restore(best_path)
        results = {
            "rows": {name: reader.count for name, reader in self.splits.items()},
            "validation_pair_id": self.splits["validation"].pair_id,
            "preprocessor_hash": self.preprocessor_hash,
            "best_epoch": best_epoch,
            "seed": self.seed,
            "loss": self.loss,
            "dropout": self.dropout,
            "weight_decay": self.weight_decay,
            "embedding_dim": self.embedding_dim,
            "hidden_width": self.hidden_width,
            "learning_rate": self.learning_rate,
            "batch_size": self.batch_size,
            "patience": self.patience,
            "stopped_epoch": history[-1]["epoch"] if history else epoch_done,
            "stop_reason": "early_stopping" if stopped_early else "max_epochs",
            "validation": self.evaluate("validation"),
        }
        (self.output_dir / "results.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8"
        )
        print(json.dumps(results, indent=2))
        return results

    def evaluate_test(self):
        """Score the sealed test split using the saved best checkpoint."""
        if not (self.output_dir / "results.json").is_file():
            raise RuntimeError(
                "Finish or resume training before evaluating the test split"
            )
        best_epoch, _, _ = self.restore(self.output_dir / "best.pt")
        reader = LabeledBatches(
            self.data_dir,
            "test",
            len(self.preprocessor.numeric_columns),
            self.preprocessor.category_sizes(),
        )
        try:
            prepared_counts = json.loads(
                (self.data_dir / "preparation.json").read_text(encoding="utf-8")
            )["counts"]
            if reader.count != prepared_counts["test"]:
                raise ValueError("Prepared test count does not match its metadata")
            self.splits["test"] = reader
            results = {
                "rows": reader.count,
                "test_pair_id": reader.pair_id,
                "preprocessor_hash": self.preprocessor_hash,
                "seed": self.seed,
                "best_epoch": best_epoch,
                "test": self.evaluate("test"),
            }
        finally:
            self.splits.pop("test", None)
            reader.close()
        (self.output_dir / "test_results.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8"
        )
        print(json.dumps(results, indent=2))
        return results


CONFIG_KEYS = {
    "epochs",
    "batch_size",
    "loss",
    "dropout",
    "weight_decay",
    "patience",
    "embedding_dim",
    "hidden_width",
    "learning_rate",
}


def load_config(path):
    """Read and check the settings for one MLP run."""
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or set(config) != CONFIG_KEYS:
        raise ValueError(
            f"MLP config must contain exactly: {', '.join(sorted(CONFIG_KEYS))}"
        )
    for key in ("epochs", "batch_size", "embedding_dim", "hidden_width", "patience"):
        minimum = 0 if key == "patience" else 1
        if type(config[key]) is not int or config[key] < minimum:
            raise ValueError(
                f"MLP config {key} must be an integer of at least {minimum}"
            )
    for key in ("dropout", "weight_decay", "learning_rate"):
        if type(config[key]) not in (int, float) or not np.isfinite(config[key]):
            raise ValueError(f"MLP config {key} must be a finite number")
    if config["loss"] not in ("huber", "mae"):
        raise ValueError("MLP config loss must be huber or mae")
    if not 0 <= config["dropout"] < 1:
        raise ValueError("MLP config dropout must be in [0, 1)")
    if config["weight_decay"] < 0:
        raise ValueError("MLP config weight_decay must be nonnegative")
    if config["learning_rate"] <= 0:
        raise ValueError("MLP config learning_rate must be positive")
    return config


def main():
    """Read command options and start a full MLP run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Evaluate the saved best.pt checkpoint on the test split",
    )
    args = parser.parse_args()
    try:
        config = load_config(args.config.expanduser())
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))
    run = FullMlpRun(
        args.data_dir.expanduser().resolve(),
        args.output_dir.expanduser().resolve(),
        seed=args.seed,
        device=args.device,
        **config,
    )
    try:
        if args.evaluate_test:
            if args.resume:
                parser.error("--evaluate-test and --resume cannot be combined")
            run.evaluate_test()
        else:
            run.run(resume=args.resume)
    finally:
        run.close()


if __name__ == "__main__":
    main()
