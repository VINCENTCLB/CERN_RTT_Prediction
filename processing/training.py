"""Progress, frozen features and epoch recovery for the two encoder pipelines."""

from time import monotonic

import numpy as np
import torch


def progress(batches, total, stage):
    """Report completed rows, including the final short batch, once per minute."""
    start = last = monotonic()
    done = 0
    for batch in batches:
        yield batch
        done += len(batch[0])
        now = monotonic()
        if done and (now - last >= 60 or done == total):
            rate = done / max(now - start, 1e-9)
            print(
                f"{stage} | {done:,}/{total:,} rows | {rate:,.0f} rows/s | "
                f"ETA {(total - done) / rate / 60:.1f} min",
                flush=True,
            )
            last = now


class FrozenBatches:
    """Cache one frozen encoder's pooled vectors and labels in host RAM for one split."""

    @torch.no_grad()
    def __init__(self, reader, encode, split):
        self.count = reader.count
        self.pair_id = reader.pair_id
        meta = reader.features.metadata
        self.offsets = np.cumsum(
            [0] + [meta.row_group(i).num_rows for i in range(meta.num_row_groups)]
        )
        self.labels = np.empty(self.count, dtype=np.float64)
        start = 0
        # Encode in larger batches without changing the head's optimizer steps.
        for numbers, categories, labels in progress(
            reader.batches(4096), self.count, f"Encoding {split}"
        ):
            vectors = encode(numbers, categories).cpu().numpy()
            if start == 0:
                self.vectors = np.empty(
                    (self.count, vectors.shape[1]), dtype=vectors.dtype
                )
            end = start + len(labels)
            self.vectors[start:end] = vectors
            self.labels[start:end] = labels
            start = end
        if start != self.count or start == 0:
            raise ValueError(f"Incomplete frozen embeddings for {split}")

    def batches(self, batch_size, shuffle=False, seed=42):
        # Match the Parquet readers' group order, within-group shuffle and tails.
        rng = np.random.default_rng(seed)
        groups = np.arange(len(self.offsets) - 1)
        if shuffle:
            rng.shuffle(groups)
        for group in groups:
            order = np.arange(self.offsets[group], self.offsets[group + 1])
            if shuffle:
                rng.shuffle(order)
            for start in range(0, len(order), batch_size):
                rows = order[start : start + batch_size]
                yield torch.from_numpy(self.vectors[rows]), None, self.labels[rows]


def save_pretraining(path, model, optimizer, history, settings):
    """Commit only complete epochs. A partial epoch can safely be repeated."""
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "history": history,
        "settings": settings,
        "torch_rng": torch.get_rng_state(),
    }
    if settings["device"] == "cuda":
        state["cuda_rng"] = torch.cuda.get_rng_state()
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def restore_pretraining(path, model, optimizer, settings):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["settings"] != settings or not all(settings["pair_ids"]):
        raise ValueError(
            "Pretraining resume requires identical data, device and settings"
        )
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["torch_rng"])
    if settings["device"] == "cuda":
        torch.cuda.set_rng_state(state["cuda_rng"])
    print(f"Restored {len(state['history'])} completed pretraining epochs", flush=True)
    return state["history"]
