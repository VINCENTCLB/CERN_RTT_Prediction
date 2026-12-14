"""Verify JepaPipelineRunner rejects an existing run directory before overwriting logs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from processing.preprocessor import FullPreprocessor
from T_JEPA.batch_JEPA import new_pair_metadata
from T_JEPA.run_JEPA import JepaExperimentConfig, JepaPipelineRunner


def _write_synthetic_prepared_cache(cache_dir: Path) -> None:
    """Create minimal valid train/validation/test prepared files + preprocessor.json."""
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

    rng = np.random.default_rng(7)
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


def test_second_run_fails_before_overwriting_pretrain_logs(tmp_path: Path, monkeypatch) -> None:
    prep_dir = tmp_path / "prepared"
    out_dir = tmp_path / "run_out"
    _write_synthetic_prepared_cache(prep_dir)

    # 1. Run seed 42 and record pretraining artifacts
    cfg_10 = JepaExperimentConfig(
        output_dir=out_dir,
        prepared_dir=prep_dir,
        batch_size=4,
        seed=10,
        pretrain_epochs=1,
        finetune_epochs=1,
        device="cpu",
        save_plots=False,
    )
    JepaPipelineRunner(cfg_10).run(resume=False)

    pretrain_history_path = out_dir / "pretrain_history.json"
    pretrain_batch_csv = out_dir / "pretrain_batches_epoch_1.csv"
    assert pretrain_history_path.exists()
    assert pretrain_batch_csv.exists()

    original_history_text = pretrain_history_path.read_text(encoding="utf-8")
    original_batch_text = pretrain_batch_csv.read_text(encoding="utf-8")

    # 2. Attempt seed 43 in the same directory; ensure pretrain() is never reached
    pretrain_called = False

    def spy_pretrain(self, log_dir: Path):
        nonlocal pretrain_called
        pretrain_called = True
        return []

    monkeypatch.setattr(JepaPipelineRunner, "pretrain", spy_pretrain)

    cfg_15 = JepaExperimentConfig(
        output_dir=out_dir,
        prepared_dir=prep_dir,
        batch_size=4,
        seed=15,
        pretrain_epochs=1,
        finetune_epochs=1,
        device="cpu",
        save_plots=False,
    )

    with pytest.raises(ValueError):
        JepaPipelineRunner(cfg_15).run(resume=False)

    assert not pretrain_called
    assert pretrain_history_path.read_text(encoding="utf-8") == original_history_text
    assert pretrain_batch_csv.read_text(encoding="utf-8") == original_batch_text
