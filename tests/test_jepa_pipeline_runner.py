"""Integration test for JepaPipelineRunner with 1 train flow and 1 validation flow."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from T_JEPA.run_JEPA import JepaExperimentConfig, JepaPipelineRunner


def _create_tiny_dataset(root_dir: Path) -> Path:
    """Create a minimal student_dataset directory with train and validation flows."""
    dataset_dir = root_dir / "student_dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    splits = {
        "train_end_inclusive": "2026-10-12T17:12:05.477960+00:00",
        "validation_end_inclusive": "2026-10-13T22:18:28.700870+00:00",
    }
    (dataset_dir / "splits.json").write_text(json.dumps(splits), encoding="utf-8")

    flows_df = pd.DataFrame([
        {
            "flow_id": "flow_train_1",
            "flow_start": "2026-10-10T10:00:00+00:00",
            "flow_end": "2026-10-10T10:00:05+00:00",
            "start_rtt": 12.5,
            "end_rtt": 14.0,
            "delta_rtt": 1.5,
            "meta.src_ip": "10.0.0.1",
            "meta.dst_ip": "10.0.0.2",
            "meta.src_port": 50001,
            "meta.dst_port": 5201,
            "meta.cric.src.name": "SITE_A",
            "meta.cric.dst.name": "SITE_B",
            "meta.cric.src.asn": 100,
            "meta.cric.dst.asn": 200,
            "meta.application": "iperf",
            "meta.experiment_name": "exp_1",
            "meta.activity_id": 1,
            "meta.ip_version": 4,
            "meta.syslog.hostname": "host_1",
            "meta.protocol": "tcp",
        },
        {
            "flow_id": "flow_val_1",
            "flow_start": "2026-10-13T08:00:00+00:00",
            "flow_end": "2026-10-13T08:00:04+00:00",
            "start_rtt": 20.0,
            "end_rtt": 21.2,
            "delta_rtt": 1.2,
            "meta.src_ip": "10.0.1.1",
            "meta.dst_ip": "10.0.1.2",
            "meta.src_port": 50002,
            "meta.dst_port": 5201,
            "meta.cric.src.name": "SITE_B",
            "meta.cric.dst.name": "SITE_C",
            "meta.cric.src.asn": 200,
            "meta.cric.dst.asn": 300,
            "meta.application": "pscheduler",
            "meta.experiment_name": "exp_2",
            "meta.activity_id": 2,
            "meta.ip_version": 4,
            "meta.syslog.hostname": "host_2",
            "meta.protocol": "tcp",
        },
    ])
    pq.write_table(pa.Table.from_pandas(flows_df, preserve_index=False), dataset_dir / "flows.parquet")
    return dataset_dir


def test_jepa_pipeline_with_one_train_and_one_val_flow(tmp_path: Path):
    dataset_dir = _create_tiny_dataset(tmp_path)
    output_dir = tmp_path / "jepa_run_1x1"

    cfg = JepaExperimentConfig(
        output_dir=output_dir,
        dataset_dir=dataset_dir,
        use_sample_prep=True,
        sample_train_rows=1,
        sample_val_rows=1,
        sample_hash_threshold=1000,
        batch_size=1,
        pretrain_epochs=1,
        finetune_epochs=1,
        patience=1,
        save_plots=False,
        seed=42,
    )

    class CheckedRunner(JepaPipelineRunner):
        def _open_loaders(self, prep_dir: Path) -> None:
            super()._open_loaders(prep_dir)
            assert self.loaders["train"].count == 1
            assert self.loaders["validation"].count == 1

    runner = CheckedRunner(cfg)
    results = runner.run()
    assert results["rows"]["train"] == 1
    assert results["rows"]["validation"] == 1    