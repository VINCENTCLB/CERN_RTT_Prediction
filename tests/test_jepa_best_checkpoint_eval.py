"""Verify JepaPipelineRunner loads best.pt weights for final validation and test evaluation."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from T_JEPA.batch_JEPA import new_pair_metadata
from T_JEPA.run_JEPA import JepaExperimentConfig, JepaPipelineRunner, main


from processing.preprocessor import FullPreprocessor


def _write_synthetic_prepared_cache(cache_dir: Path) -> None:
    """Create minimal valid train, validation, and test Parquet files + preprocessor.json."""
    cache_dir.mkdir(parents=True, exist_ok=True)

    base_prep = FullPreprocessor()
    numeric_cols = base_prep.numeric_columns
    category_cols = base_prep.category_columns
    num_features = len(numeric_cols)
    num_cats = len(category_cols)

    prep_state = {
        "numeric_columns": numeric_cols,
        "category_columns": category_cols,
        "medians": [0.0] * num_features,
        "scales": [1.0] * num_features,
        "vocabularies": {col: {"a": 2, "b": 3} for col in category_cols},
        "target_center": 10.0,
        "target_scale": 2.0,
    }
    (cache_dir / "preprocessor.json").write_text(json.dumps(prep_state), encoding="utf-8")

    feat_schema = pa.schema([
        ("row_id", pa.int64()),
        ("x_num", pa.list_(pa.float32(), num_features)),
        ("x_cat", pa.list_(pa.int64(), num_cats)),
    ])
    tgt_schema = pa.schema([("row_id", pa.int64()), ("y", pa.float64())])

    rng = np.random.default_rng(123)
    counts = {}
    for split, n_rows in (("train", 8), ("validation", 4), ("test", 4)):
        counts[split] = n_rows
        metadata = new_pair_metadata(split)
        row_ids = pa.array(np.arange(n_rows, dtype=np.int64))
        x_num = rng.normal(size=(n_rows, num_features)).astype(np.float32)
        x_cat = rng.integers(0, 4, size=(n_rows, num_cats), dtype=np.int64)
        y = rng.normal(loc=10.0, scale=5.0, size=(n_rows,)).astype(np.float64)

        with pq.ParquetWriter(cache_dir / f"{split}_features.parquet", feat_schema.with_metadata(metadata)) as fw:
            fw.write_table(
                pa.table({
                    "row_id": row_ids,
                    "x_num": pa.FixedSizeListArray.from_arrays(
                        pa.array(x_num.reshape(-1), type=pa.float32()), num_features
                    ),
                    "x_cat": pa.FixedSizeListArray.from_arrays(
                        pa.array(x_cat.reshape(-1), type=pa.int64()), num_cats
                    ),
                })
            )
        with pq.ParquetWriter(cache_dir / f"{split}_targets.parquet", tgt_schema.with_metadata(metadata)) as tw:
            tw.write_table(pa.table({"row_id": row_ids, "y": pa.array(y, type=pa.float64())}))

    (cache_dir / "preparation.json").write_text(
        json.dumps({
            "counts": counts,
            "numeric_columns": numeric_cols,
            "category_columns": category_cols,
        }),
        encoding="utf-8",
    )

def test_default_command_leaves_test_files_unopened(tmp_path: Path, monkeypatch):
    prep_dir = tmp_path / "prepared"
    out_dir = tmp_path / "run_out"
    _write_synthetic_prepared_cache(prep_dir)
    (prep_dir / "test_features.parquet").write_bytes(b"sealed")
    (prep_dir / "test_targets.parquet").write_bytes(b"sealed")
    monkeypatch.setattr("T_JEPA.run_JEPA.JepaPlotter", lambda _: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_JEPA",
            "--prepared-dir",
            str(prep_dir),
            "--output-dir",
            str(out_dir),
            "--device",
            "cpu",
            "--batch-size",
            "4",
            "--pretrain-epochs",
            "1",
            "--finetune-epochs",
            "1",
        ],
    )

    main()

    results = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    assert "validation" in results
    assert "test" not in results
    assert "test" not in results["rows"]


def test_final_evaluation_uses_best_checkpoint_not_last(tmp_path: Path, monkeypatch) -> None:
    prep_dir = tmp_path / "prepared"
    out_dir = tmp_path / "run_out"
    _write_synthetic_prepared_cache(prep_dir)

    cfg = JepaExperimentConfig(
        output_dir=out_dir,
        prepared_dir=prep_dir,
        batch_size=4,
        seed=42,
        patience=5,
        pretrain_epochs=1,
        finetune_epochs=2,
        head_lr=0.5,
        device="cpu",
        save_plots=False,
        include_test=True,
    )
    runner = JepaPipelineRunner(cfg)
    original_finetune = runner.finetune

    def finetune_without_test(*args, **kwargs):
        assert "test" not in runner.loaders
        result = original_finetune(*args, **kwargs)
        assert "test" not in runner.loaders
        return result

    monkeypatch.setattr(runner, "finetune", finetune_without_test)

    # Make epoch 1 score better on validation than epoch 2 so best.pt != last.pt
    val_maes = iter([1.0, 999.0])
    orig_eval_split = runner.evaluate_split

    def fake_eval_split(split: str, writer=None, epoch=None, phase=None, max_batches=None):
        metrics = orig_eval_split(
            split, writer=writer, epoch=epoch, phase=phase, max_batches=max_batches
        )
        if phase == "validation":
            metrics["jepa"]["mae"] = next(val_maes)
        return metrics

    monkeypatch.setattr(runner, "evaluate_split", fake_eval_split)

    # Intercept right before final validation/test scoring: overwrite last.pt weights with large values
    # while leaving best.pt intact, then restore real evaluate_split to compute actual metrics.
    real_write_text = Path.write_text

    def corrupt_last_before_final_eval(self: Path, data: str, *args, **kwargs):
        if self.name == "history.json" and (out_dir / "best.pt").exists() and (out_dir / "last.pt").exists():
            last_state = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=False)
            for tensor in last_state["model"].values():
                if torch.is_floating_point(tensor):
                    tensor.fill_(1e5)
            torch.save(last_state, out_dir / "last.pt")
            monkeypatch.setattr(runner, "evaluate_split", orig_eval_split)
        return real_write_text(self, data, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", corrupt_last_before_final_eval)

    results = runner.run()

    assert results["best_epoch"] == 1
    assert "validation" in results and "test" in results
    assert np.isfinite(results["validation"]["jepa"]["mae"])
    assert np.isfinite(results["test"]["jepa"]["mae"])
    # Because last.pt was filled with 1e5, unscaled MAE would be ~1e5 if last.pt had been used
    assert results["validation"]["jepa"]["mae"] < 1e4
    assert results["test"]["jepa"]["mae"] < 1e4
