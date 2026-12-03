import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import duckdb
import numpy as np


spec = importlib.util.spec_from_file_location(
    'flow_data', Path(__file__).resolve().parents[1] / 'processing' / 'streaming_flows.py')
flow_data = importlib.util.module_from_spec(spec)
spec.loader.exec_module(flow_data)


class FlowDataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.splits = {
            'train_end_inclusive': '2026-10-12T17:12:05.477960+00:00',
            'validation_end_inclusive': '2026-10-13T22:18:28.700870+00:00',
        }
        (self.root / 'splits.json').write_text(json.dumps(self.splits))
        con = duckdb.connect()
        con.execute('''CREATE TABLE flows (
            flow_start VARCHAR, flow_end VARCHAR, start_rtt DOUBLE, end_rtt DOUBLE,
            delta_rtt DOUBLE, "meta.application" VARCHAR, "meta.experiment_name" VARCHAR,
            "meta.activity_id" BIGINT, "meta.ip_version" BIGINT,
            endpoints_reversed BOOLEAN, flow_id VARCHAR)''')
        records = [
            # Equivalent timezone offset exactly at the inclusive train boundary.
            ('2026-10-12T13:12:05.477960-04:00','2026-10-12T17:12:05.477960+00:00',3,2,-1,'app','cms',1,6,False),
            ('2026-10-11T12:00:00+00:00','2026-10-11T13:00:00+00:00',3,0,-3,None,'cms',2,4,True),
            ('2026-10-11T12:00:00+00:00','2026-10-13T00:00:00+00:00',3,4,1,'app','cms',3,6,False),
            ('2026-10-10T12:00:00+00:00','2026-10-10T13:00:00+00:00',0,1,1,'app','cms',4,6,True),
            ('2026-10-12T17:12:05.477961+00:00','2026-10-13T22:18:28.700870+00:00',3,4,1,'app','atlas',5,4,False),
            ('2026-10-13T20:00:00+00:00','2026-10-14T00:00:00+00:00',3,4,1,'app','atlas',6,4,False),
            ('2026-10-13T22:18:28.700871+00:00','2026-10-14T00:00:00+00:00',3,4,1,'app','atlas',7,4,False),
            ('not-a-time','2026-10-11T13:00:00+00:00',3,4,1,'app','cms',8,6,False),
        ]
        con.executemany('INSERT INTO flows VALUES (?,?,?,?,?,?,?,?,?,?,?)',
                        [(*record, str(i)) for i, record in enumerate(records)])
        path = str(self.root / 'flows.parquet').replace("'", "''")
        con.execute(f"COPY flows TO '{path}' (FORMAT PARQUET)")
        con.close()

    def tearDown(self):
        self.tmp.cleanup()

    def test_supervised_boundaries_filters_and_small_batches(self):
        batches = list(flow_data.iter_batches(self.root, 'train', batch_size=1))
        self.assertEqual(len(batches), 2)
        self.assertTrue(all(len(records) <= 1 for records, _ in batches))
        records = [record for batch, _ in batches for record in batch]
        self.assertEqual({row['meta.activity_id'] for row in records}, {1, 4})
        self.assertTrue(all(set(record) == set(flow_data.INPUT_FIELDS) for record in records))
        self.assertEqual(sorted(np.concatenate([targets for _, targets in batches])), [-1, 1])
        validation = list(flow_data.iter_batches(self.root, 'validation', batch_size=10))
        self.assertEqual([r['meta.activity_id'] for batch, _ in validation for r in batch], [5])

    def test_ssl_keeps_start_records_and_returns_no_labels(self):
        batches = list(flow_data.iter_batches(self.root, 'train', batch_size=2, supervised=False))
        self.assertTrue(all(targets is None for _, targets in batches))
        records = [r for batch, _ in batches for r in batch]
        self.assertEqual({r['meta.activity_id'] for r in records}, {1, 2, 3, 4})
        self.assertTrue(all('delta_rtt' not in r and 'flow_end' not in r for r in records))

    def test_ssl_does_not_require_end_columns(self):
        ssl_root = self.root / 'start_only'
        ssl_root.mkdir()
        (ssl_root / 'splits.json').write_text(json.dumps(self.splits))
        con = duckdb.connect()
        source = str(self.root / 'flows.parquet').replace("'", "''")
        dest = str(ssl_root / 'flows.parquet').replace("'", "''")
        fields = ', '.join('"' + field + '"' for field in flow_data.INPUT_FIELDS)
        con.execute(f"COPY (SELECT {fields} FROM read_parquet('{source}')) TO '{dest}' (FORMAT PARQUET)")
        con.close()
        batches = list(flow_data.iter_batches(ssl_root, 'train', supervised=False, batch_size=2))
        self.assertEqual(sum(len(batch) for batch, _ in batches), 4)
        self.assertTrue(all(targets is None for _, targets in batches))

    def test_supervised_cutoff_can_be_disabled_explicitly(self):
        batches = list(flow_data.iter_batches(self.root, 'train', batch_size=3,
                                             require_end_by_cutoff=False))
        self.assertEqual({r['meta.activity_id'] for batch, _ in batches for r in batch}, {1, 3, 4})

    def test_rejects_test_partition_and_invalid_parameters(self):
        for options in ({'split':'test'}, {'split':'train','batch_size':0},
                        {'split':'train','max_rows':0}, {'split':'train','batch_size':True},
                        {'split':'train','hash_threshold':1001}, {'split':'train','seed':True}):
            with self.assertRaises(ValueError):
                list(flow_data.iter_batches(self.root, **options))
        batches = list(flow_data.iter_batches(self.root, 'train', max_rows=1))
        self.assertEqual(sum(len(batch) for batch, _ in batches), 1)

    def test_hash_selection_is_repeatable_and_does_not_change_fields(self):
        def selected(seed):
            return {r['meta.activity_id'] for batch, _ in
                    flow_data.iter_batches(self.root, 'train', supervised=False, batch_size=2,
                                           hash_modulus=2, hash_threshold=1, seed=seed)
                    for r in batch}
        self.assertEqual(selected(42), selected(42))
        self.assertTrue(selected(42).issubset({1,2,3,4}))
        full = {r['meta.activity_id'] for batch, _ in
                flow_data.iter_batches(self.root, 'train', supervised=False,
                                       hash_modulus=2, hash_threshold=2)
                for r in batch}
        self.assertEqual(full, {1,2,3,4})


if __name__ == '__main__':
    unittest.main()
