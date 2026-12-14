"""Verify final evaluation requires a nonempty, labeled validation split."""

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


def _write_prepared_cache(
    cache_dir: Path,
    *,
    validation_rows: int,
    include_validation_targets: bool,
) -> None:
    """Create train and test data plus the requested validation split."""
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
    for split, n_rows in (("train", 8), ("validation", validation_rows), ("test", 4)):
        counts[split] = n_rows
        metadata = new_pair_metadata(split)
        row_ids = pa.array(np.arange(n_rows, dtype=np.int64))
        x_num = rng.normal(size=(n_rows, num_features)).astype(np.float32)
        x_cat = rng.integers(0, 4, size=(n_rows, num_cats), dtype=np.int64)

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

        if split != "validation" or include_validation_targets:
            y = rng.normal(loc=10.0, scale=5.0, size=(n_rows,)).astype(np.float64)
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


@pytest.mark.parametrize(
    ("validation_rows", "include_validation_targets"),
    [
        pytest.param(4, False, id="missing-target-file"),
        pytest.param(0, True, id="empty-split"),
    ],
)
def test_unusable_validation_stops_best_selection_and_test_eval(
    tmp_path: Path, validation_rows: int, include_validation_targets: bool
) -> None:
    prep_dir = tmp_path / "prepared"
    out_dir = tmp_path / "run_output"
    _write_prepared_cache(
        prep_dir,
        validation_rows=validation_rows,
        include_validation_targets=include_validation_targets,
    )

    cfg = JepaExperimentConfig(
        output_dir=out_dir,
        prepared_dir=prep_dir,
        batch_size=4,
        seed=42,
        pretrain_epochs=1,
        finetune_epochs=2,
        device="cpu",
        save_plots=False,
    )

    with pytest.raises(ValueError, match="[Vv]alidation"):
        JepaPipelineRunner(cfg).run()

    # Neither a validation-selected best checkpoint nor final test/results artifacts should be produced
    assert not (out_dir / "best.pt").exists()
    assert not (out_dir / "results.json").exists()
