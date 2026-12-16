import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq

from processing.flow_data import FlowData
from processing.ip_addresses import IpPrefixes


class ProcessingTests(unittest.TestCase):
    def test_prefixes(self):
        prefixes = IpPrefixes()
        self.assertEqual(
            prefixes.for_address("192.0.2.10"),
            (4, "192.0.0.0/16"),
        )
        self.assertEqual(
            prefixes.for_address("2001:db8:1:2::1"),
            (6, "2001:d00::/24"),
        )
        row = prefixes.table(["2001:db8:1:2::1"]).iloc[0]
        self.assertEqual(row["prefix"], "2001:d00::/24")
        self.assertEqual(
            prefixes.table(["192.0.2.10"]).columns.tolist(), ["ip", "version", "prefix"]
        )

    def test_split_boundaries(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        dataset = root / "student_dataset"
        dataset.mkdir()
        cutoffs = {
            "train_end_inclusive": "2026-10-12T17:12:05.477960+00:00",
            "validation_end_inclusive": "2026-10-13T22:18:28.700870+00:00",
        }
        (dataset / "splits.json").write_text(json.dumps(cutoffs), encoding="utf-8")
        flows = pa.table({"flow_start": [cutoffs["train_end_inclusive"]]})
        pq.write_table(flows, dataset / "flows.parquet")

        data = FlowData(root)
        self.addCleanup(data.con.close)
        rows = data.query(f"""
            SELECT {data.split_label()} AS split
            FROM (VALUES
                ('2026-10-12T13:12:05.477960-04:00'),
                ('2026-10-12T17:12:05.481692+00:00'),
                ('2026-10-13T22:18:28.700870+00:00'),
                ('2026-10-13T22:18:28.701549+00:00')
            ) AS times(flow_start)
        """)
        self.assertEqual(
            rows["split"].tolist(), ["train", "validation", "validation", "test"]
        )


if __name__ == "__main__":
    unittest.main()
