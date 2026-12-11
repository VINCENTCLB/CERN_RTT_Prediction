from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from processing.preprocessor import FullPreprocessor
from T_JEPA.run_JEPA import JepaExperimentConfig, JepaPipelineRunner


def _base_row(
    *,
    flow_id: str,
    flow_start: str,
    flow_end: str,
    activity_id,
    start_rtt: float = 12.0,
    delta_rtt: float = 1.5,
) -> dict:
    return {
        "flow_id": flow_id,
        "flow_start": flow_start,
        "flow_end": flow_end,
        "start_rtt": start_rtt,
        "end_rtt": start_rtt + delta_rtt,
        "delta_rtt": delta_rtt,
        "meta.src_ip": "192.0.2.10",
        "meta.dst_ip": "198.51.100.20",
        "meta.src_port": 50000,
        "meta.dst_port": 443,
        "meta.cric.src.name": "SITE_A",
        "meta.cric.dst.name": "SITE_B",
        "meta.cric.src.asn": 65001,
        "meta.cric.dst.asn": 65002,
        "meta.application": "ps",
        "meta.experiment_name": "exp1",
        "meta.activity_id": activity_id,
        "meta.ip_version": 4,
        "meta.syslog.hostname": "host1",
        "meta.protocol": "tcp",
    }


def _write_dataset_with_val_id(dataset_dir: Path, val_activity_id) -> None:
    """Write 8 identical training flows (activity_id=123) and 1 validation flow."""
    dataset_dir.mkdir(parents=True, exist_ok=True)
    splits = {
        "train_end_inclusive": "2026-10-12T23:59:59+00:00",
        "validation_end_inclusive": "2026-10-13T23:59:59+00:00",
    }
    (dataset_dir / "splits.json").write_text(json.dumps(splits), encoding="utf-8")

    # Identical training flows (same RTT, ports, prefixes, metadata, and network ID 123)
    rows = [
        _base_row(
            flow_id=f"train_{i}",
            flow_start=f"2026-10-10T00:0{i}:00+00:00",
            flow_end=f"2026-10-10T00:0{i}:05+00:00",
            activity_id=123,
        )
        for i in range(8)
    ]
    # Single validation flow whose network ID is toggled between 123 and missing (None)
    rows.append(
        _base_row(
            flow_id="val_0",
            flow_start="2026-10-13T01:00:00+00:00",
            flow_end="2026-10-13T01:00:05+00:00",
            activity_id=val_activity_id,
        )
    )

    df = pd.DataFrame(rows)
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), dataset_dir / "flows.parquet")


def _run_prepare_only(tmp_path: Path, tag: str, val_activity_id):
    dataset_dir = tmp_path / f"ds_{tag}"
    out_dir = tmp_path / f"out_{tag}"
    _write_dataset_with_val_id(dataset_dir, val_activity_id)

    cfg = JepaExperimentConfig(
        output_dir=out_dir,
        dataset_dir=dataset_dir,
        use_sample_prep=True,
        sample_train_rows=8,
        sample_val_rows=1,
        sample_hash_threshold=1000,
        save_plots=False,
        seed=42,
    )
    runner = JepaPipelineRunner(cfg)
    prep_dir = runner.prepare_cache()
    prep = FullPreprocessor.load(prep_dir / "preprocessor.json")

    train_tbl = pq.read_table(prep_dir / "train_features.parquet")
    val_tbl = pq.read_table(prep_dir / "validation_features.parquet")

    train_num = np.stack(train_tbl["x_num"].to_pylist())
    train_cat = np.stack(train_tbl["x_cat"].to_pylist())
    val_cat = np.stack(val_tbl["x_cat"].to_pylist())
    return prep, train_num, train_cat, val_cat


def test_same_id_format_and_identical_training_inputs_when_val_missing(tmp_path: Path) -> None:
    prep_with_val, train_num_a, train_cat_a, val_cat_a = _run_prepare_only(
        tmp_path, "val_present", val_activity_id=123
    )
    prep_missing_val, train_num_b, train_cat_b, val_cat_b = _run_prepare_only(
        tmp_path, "val_missing", val_activity_id=None
    )

    act_col = prep_missing_val.category_columns.index("meta.activity_id")
    vocab = prep_missing_val.vocabularies["meta.activity_id"]

    # 1. Saved vocabulary key and transform lookup use the same canonical format ("123", not "123.0")
    assert "123" in vocab
    assert "123.0" not in vocab
    assert prep_with_val.vocabularies["meta.activity_id"] == vocab

    # 2. All 8 training rows have known ID (>= 2), not unknown (1) or missing (0)
    assert train_cat_a.shape[0] == 8
    assert train_cat_b.shape[0] == 8
    assert np.all(train_cat_a[:, act_col] >= 2)
    assert np.all(train_cat_b[:, act_col] >= 2)

    # 3. Changing only the validation value leaves all training inputs identical
    assert np.array_equal(train_cat_a, train_cat_b)
    assert np.allclose(train_num_a, train_num_b, rtol=0.0, atol=0.0)

    # 4. Validation row reflects its own value: known when 123, missing (0) when None
    assert val_cat_a[0, act_col] == vocab["123"]
    assert val_cat_b[0, act_col] == 0