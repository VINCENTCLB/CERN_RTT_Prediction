"""Parity tests verifying that sample preprocessing matches full-data preprocessing."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from MLP.prepare import FullDataPreparation
from MLP.prepare_sample import prepare_sample
from processing.feature_builder import FeatureBuilder
from processing.preprocessor import FullPreprocessor
from T_JEPA.run_JEPA import JepaPipelineRunner


def _create_synthetic_dataset(root: Path) -> Path:
    """Create a small student_dataset with multiple flows across splits, weekdays, and IP versions."""
    dataset_dir = root / "student_dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    splits = {
        "train_end_inclusive": "2026-10-12T23:59:59+00:00",
        "validation_end_inclusive": "2026-10-13T23:59:59+00:00",
        "splits": {
            "train": {"row_count": 4},
            "validation": {"row_count": 2},
            "test": {"row_count": 1},
        },
    }
    (dataset_dir / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")

    # 2026-10-08 is Thursday -> DuckDB dow = 4 (pandas dayofweek = 3)
    # 2026-10-11 is Sunday   -> DuckDB dow = 0 (pandas dayofweek = 6)
    # 2026-10-13 is Tuesday  -> DuckDB dow = 2 (pandas dayofweek = 1)
    # 2026-10-14 is Wednesday-> DuckDB dow = 3 (pandas dayofweek = 2)
    rows = [
        # --- Train flows (4) ---
        {
            "flow_id": "flow-thu-ipv4",
            "flow_start": "2026-10-08T14:30:00+00:00",  # Thursday -> 4
            "flow_end": "2026-10-08T14:30:05+00:00",
            "start_rtt": 12.5,
            "end_rtt": 15.0,
            "delta_rtt": 2.5,
            "meta.src_ip": "192.0.2.10",        # -> 192.0.0.0/16
            "meta.dst_ip": "198.51.100.20",     # -> 198.51.0.0/16
            "meta.src_port": 52345,
            "meta.dst_port": 443,
            "meta.protocol": "TCP",
            "meta.cric.src.name": "CERN-PROD",
            "meta.cric.dst.name": "BNL-ATLAS",
            "meta.cric.src.asn": 513,
            "meta.cric.dst.asn": 43,
            "meta.application": "xrootd",
            "meta.experiment_name": "atlas",
            "meta.activity_id": 1,
            "meta.ip_version": 4,
            "meta.syslog.hostname": "host-a.cern.ch",
            "endpoints_match": True,
            "endpoints_reversed": False,
            "start_fields_match": True,
        },
        {
            "flow_id": "flow-sun-ipv6",
            "flow_start": "2026-10-11T03:15:00+00:00",  # Sunday -> 0
            "flow_end": "2026-10-11T03:15:10+00:00",
            "start_rtt": 45.0,
            "end_rtt": 40.0,
            "delta_rtt": -5.0,
            "meta.src_ip": "2001:db8:85a3::8a2e:370:7334",  # -> 2001:db8:8500::/24
            "meta.dst_ip": "2001:db8:1234::1",             # -> 2001:db8:1200::/24
            "meta.src_port": 41000,
            "meta.dst_port": 1094,
            "meta.protocol": "TCP",
            "meta.cric.src.name": "FNAL",
            "meta.cric.dst.name": "CERN-PROD",
            "meta.cric.src.asn": 3152,
            "meta.cric.dst.asn": 513,
            "meta.application": "gridftp",
            "meta.experiment_name": "cms",
            "meta.activity_id": 2,
            "meta.ip_version": 6,
            "meta.syslog.hostname": "host-b.fnal.gov",
            "endpoints_match": True,
            "endpoints_reversed": False,
            "start_fields_match": True,
        },
        {
            "flow_id": "flow-mon-missing-cric",
            "flow_start": "2026-10-12T00:05:00+00:00",  # Monday -> 1
            "flow_end": "2026-10-12T00:05:02+00:00",
            "start_rtt": 5.2,
            "end_rtt": 6.0,
            "delta_rtt": 0.8,
            "meta.src_ip": "10.24.88.1",        # -> 10.24.0.0/16
            "meta.dst_ip": "172.16.99.5",       # -> 172.16.0.0/16
            "meta.src_port": 33000,
            "meta.dst_port": 8080,
            "meta.protocol": "UDP",
            "meta.cric.src.name": None,
            "meta.cric.dst.name": None,
            "meta.cric.src.asn": None,
            "meta.cric.dst.asn": None,
            "meta.application": "perfsonar",
            "meta.experiment_name": "lhcb",
            "meta.activity_id": 3,
            "meta.ip_version": 4,
            "meta.syslog.hostname": "host-c.example.org",
            "endpoints_match": True,
            "endpoints_reversed": False,
            "start_fields_match": True,
        },
        {
            "flow_id": "flow-fri-ipv4",
            "flow_start": "2026-10-09T23:50:00+00:00",  # Friday -> 5
            "flow_end": "2026-10-09T23:50:03+00:00",
            "start_rtt": 88.0,
            "end_rtt": 95.5,
            "delta_rtt": 7.5,
            "meta.src_ip": "192.0.2.250",       # -> 192.0.0.0/16
            "meta.dst_ip": "203.0.113.7",       # -> 203.0.0.0/16
            "meta.src_port": 60001,
            "meta.dst_port": 443,
            "meta.protocol": "TCP",
            "meta.cric.src.name": "DESY",
            "meta.cric.dst.name": "INFN",
            "meta.cric.src.asn": 1754,
            "meta.cric.dst.asn": 137,
            "meta.application": "fts",
            "meta.experiment_name": "atlas",
            "meta.activity_id": 1,
            "meta.ip_version": 4,
            "meta.syslog.hostname": "host-d.desy.de",
            "endpoints_match": True,
            "endpoints_reversed": False,
            "start_fields_match": True,
        },
        # --- Validation flows (2) ---
        {
            "flow_id": "flow-val-tue-seen",
            "flow_start": "2026-10-13T09:10:00+00:00",  # Tuesday -> 2
            "flow_end": "2026-10-13T09:10:04+00:00",
            "start_rtt": 14.0,
            "end_rtt": 16.0,
            "delta_rtt": 2.0,
            "meta.src_ip": "192.0.2.10",        # -> 192.0.0.0/16
            "meta.dst_ip": "198.51.100.99",     # -> 198.51.0.0/16
            "meta.src_port": 51000,
            "meta.dst_port": 443,
            "meta.protocol": "TCP",
            "meta.cric.src.name": "CERN-PROD",
            "meta.cric.dst.name": "BNL-ATLAS",
            "meta.cric.src.asn": 513,
            "meta.cric.dst.asn": 43,
            "meta.application": "xrootd",
            "meta.experiment_name": "atlas",
            "meta.activity_id": 1,
            "meta.ip_version": 4,
            "meta.syslog.hostname": "host-a.cern.ch",
            "endpoints_match": True,
            "endpoints_reversed": False,
            "start_fields_match": True,
        },
        {
            "flow_id": "flow-val-tue-unseen",
            "flow_start": "2026-10-13T18:45:00+00:00",  # Tuesday -> 2
            "flow_end": "2026-10-13T18:45:06+00:00",
            "start_rtt": 30.0,
            "end_rtt": 28.0,
            "delta_rtt": -2.0,
            "meta.src_ip": "198.18.42.1",       # -> 198.18.0.0/16 (unseen prefix -> <UNK>=1)
            "meta.dst_ip": "203.0.113.88",      # -> 203.0.0.0/16
            "meta.src_port": 49152,
            "meta.dst_port": 9000,
            "meta.protocol": "TCP",
            "meta.cric.src.name": "UNSEEN-SITE",
            "meta.cric.dst.name": "INFN",
            "meta.cric.src.asn": 999999,
            "meta.cric.dst.asn": 137,
            "meta.application": "new-app",
            "meta.experiment_name": "alice",
            "meta.activity_id": 99,
            "meta.ip_version": 4,
            "meta.syslog.hostname": "unseen.example.edu",
            "endpoints_match": True,
            "endpoints_reversed": False,
            "start_fields_match": True,
        },
        # --- Test flow (1) ---
        {
            "flow_id": "flow-test-wed",
            "flow_start": "2026-10-14T11:00:00+00:00",  # Wednesday -> 3
            "flow_end": "2026-10-14T11:00:01+00:00",
            "start_rtt": 10.0,
            "end_rtt": 11.0,
            "delta_rtt": 1.0,
            "meta.src_ip": "192.0.2.10",
            "meta.dst_ip": "198.51.100.20",
            "meta.src_port": 50000,
            "meta.dst_port": 443,
            "meta.protocol": "TCP",
            "meta.cric.src.name": "CERN-PROD",
            "meta.cric.dst.name": "BNL-ATLAS",
            "meta.cric.src.asn": 513,
            "meta.cric.dst.asn": 43,
            "meta.application": "xrootd",
            "meta.experiment_name": "atlas",
            "meta.activity_id": 1,
            "meta.ip_version": 4,
            "meta.syslog.hostname": "host-a.cern.ch",
            "endpoints_match": True,
            "endpoints_reversed": False,
            "start_fields_match": True,
        },
    ]

    df = pd.DataFrame(rows)
    for col in ("meta.cric.src.asn", "meta.cric.dst.asn", "meta.activity_id", "meta.ip_version"):
        df[col] = df[col].astype("Int64")

    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), dataset_dir / "flows.parquet")
    return dataset_dir


def test_sample_and_full_preprocessing_match_for_same_flows(tmp_path: Path) -> None:
    """Ensure sample feature building and full preprocessing produce identical features for identical flows."""
    dataset_dir = _create_synthetic_dataset(tmp_path)

    # 1. Run the full preparation pipeline (FeatureBuilder + FullPreprocessor)
    full_out = tmp_path / "full_prepared"
    FullDataPreparation(dataset_dir=dataset_dir, output_dir=full_out).run()
    full_source_df = pq.read_table(full_out / "source.parquet").to_pandas()
    full_preprocessor = FullPreprocessor.load(full_out / "preprocessor.json")

    # 2. Run sample extraction for all 4 train and 2 validation flows (threshold=1000 selects all)
    sample_raw_out = tmp_path / "sample_raw"
    prepare_sample(
        dataset_dir=dataset_dir,
        output_dir=sample_raw_out,
        train_rows=4,
        validation_rows=2,
        threshold=1000,
        seed=42,
    )

    for split in ("train", "validation"):
        raw_split_df = pq.read_table(sample_raw_out / f"{split}.parquet").to_pandas()

        # Align sample ordering with full_source_df via flow_id so row-by-row comparison is exact
        full_split_df = full_source_df[full_source_df["split"] == split].reset_index(drop=True)
        raw_flows = pq.read_table(dataset_dir / "flows.parquet").to_pandas()
        split_flow_ids = raw_flows.loc[
            raw_flows["flow_id"].isin(raw_split_df["flow_id"]), ["flow_id", "flow_start", "meta.src_ip", "meta.dst_ip"]
        ]
        ordered_sample_raw = (
            split_flow_ids[["flow_id"]]
            .merge(raw_split_df, on="flow_id", how="inner")
            .reset_index(drop=True)
        )

        sample_feat_df = JepaPipelineRunner._build_sample_features(
            ordered_sample_raw, split=split, dataset_dir=dataset_dir
        )

        # Verify specific regression cases called out in PR review
        if split == "train":
            thu_row = sample_feat_df.iloc[0]
            assert thu_row["src_prefix"] == "192.0.0.0/16"
            assert thu_row["dst_prefix"] == "198.51.0.0/16"
            assert int(thu_row["day_of_week_utc"]) == 4  # Thursday = 4 in DuckDB dow

            sun_row = sample_feat_df.iloc[1]
            assert sun_row["src_prefix"] == "2001:d00::/24"
            assert int(sun_row["day_of_week_utc"]) == 0  # Sunday = 0 in DuckDB dow

        
        sample_feat_df = JepaPipelineRunner._build_sample_features(
            ordered_sample_raw, split=split, dataset_dir=dataset_dir
        )

        # Align full_split_df to sample_feat_df using feature columns present in both
        join_cols = [
            "hour_utc",
            "day_of_week_utc",
            "src_prefix",
            "dst_prefix",
            "meta.src_port",
        ]
        full_split_df = (
            sample_feat_df[join_cols]
            .merge(full_split_df, on=join_cols, how="inner")
            .reset_index(drop=True)
        )
        
        # Verify all derived columns match FeatureBuilder output exactly
        for col in ("split", "hour_utc", "day_of_week_utc", "src_prefix", "dst_prefix"):
            pd.testing.assert_series_equal(
                sample_feat_df[col].reset_index(drop=True),
                full_split_df[col].reset_index(drop=True),
                check_dtype=False,
                obj=f"{split}.{col}",
            )

        # Verify transformed numeric and categorical arrays match under the shared preprocessor
        sample_num, sample_cat = full_preprocessor.transform(sample_feat_df)
        full_num, full_cat = full_preprocessor.transform(full_split_df)

        np.testing.assert_allclose(sample_num, full_num, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(sample_cat, full_cat)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])