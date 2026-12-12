import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from MLP.prepare_sample import prepare_sample


class PrepareSampleTests(unittest.TestCase):
    def test_sample_keeps_raw_ips_and_eligible_labels_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "student_dataset"
            dataset.mkdir()
            starts = ["2026-01-01T12:00:00Z", "2026-01-01T12:00:00Z",
                      "2026-01-03T12:00:00Z", "2026-01-05T12:00:00Z",
                      "2026-01-01T12:00:00Z", "2026-01-01T12:00:00Z"]
            ends = ["2026-01-01T13:00:00Z", "2026-01-03T13:00:00Z",
                    "2026-01-03T13:00:00Z", "2026-01-05T13:00:00Z",
                    "2026-01-01T13:00:00Z", "2026-01-01T13:00:00Z"]
            columns = {"flow_id": ["a", "b", "c", "d", "e", "f"], "flow_start": starts,
                       "flow_end": ends, "start_rtt": [4.0] * 6,
                       "end_rtt": [2.0, 2.0, 2.0, 2.0, 0.0, 2.0],
                       "delta_rtt": [-2.0, -2.0, -2.0, -2.0, -4.0, float("nan")],
                       "meta.src_ip": ["192.0.2.1"] * 6,
                       "meta.dst_ip": ["2001:db8::1"] * 6,
                       "meta.src_port": [1000] * 6, "meta.dst_port": [2000] * 6,
                       "meta.cric.src.name": ["src"] * 6,
                       "meta.cric.dst.name": ["dst"] * 6,
                       "meta.cric.src.asn": [1] * 6,
                       "meta.cric.dst.asn": [2] * 6,
                       "meta.application": ["app"] * 6,
                       "meta.experiment_name": ["exp"] * 6,
                       "meta.activity_id": [3] * 6,
                       "meta.ip_version": [4] * 6,
                       "meta.syslog.hostname": ["host"] * 6}
            pq.write_table(pa.table(columns), dataset / "flows.parquet")
            (dataset / "splits.json").write_text(json.dumps({
                "train_end_inclusive": "2026-01-02T00:00:00Z",
                "validation_end_inclusive": "2026-01-04T00:00:00Z",
            }), encoding="utf-8")
            output = root / "sample"
            summary = prepare_sample(dataset, output, 1, 1, threshold=1000)
            self.assertEqual(summary["counts"], {"train": 1, "validation": 1})
            train = pq.read_table(output / "train.parquet").to_pydict()
            validation = pq.read_table(output / "validation.parquet").to_pydict()
            self.assertEqual(train["flow_id"], ["a"])
            self.assertEqual(validation["flow_id"], ["c"])
            self.assertEqual(train["meta.src_ip"], ["192.0.2.1"])
            self.assertFalse(any(column.startswith("meta.cric.") for column in train))
            self.assertNotIn("flow_end", train)
            self.assertNotIn("end_rtt", train)
            with self.assertRaisesRegex(ValueError, "new output directory"):
                prepare_sample(dataset, output, 1, 1, threshold=1000)


if __name__ == "__main__":
    unittest.main()
