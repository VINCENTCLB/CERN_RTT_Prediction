import json
import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import duckdb
import pyarrow.parquet as pq


SCRIPT = Path(__file__).resolve().parents[1] / 'prepare_data.py'


class PrepareDataTests(unittest.TestCase):
    def test_train_fitted_state_and_separated_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset, result = root / 'dataset', root / 'prepared'
            dataset.mkdir()
            con = duckdb.connect()
            con.execute('''CREATE TABLE flows (flow_id VARCHAR, flow_start VARCHAR, flow_end VARCHAR,
                start_rtt DOUBLE, end_rtt DOUBLE, delta_rtt DOUBLE, "meta.application" VARCHAR,
                "meta.experiment_name" VARCHAR, "meta.activity_id" BIGINT, "meta.ip_version" BIGINT,
                "meta.cric.src.name" VARCHAR, "meta.cric.dst.name" VARCHAR)''')
            rows = [
                ('a','2026-01-01T12:00:00+00:00','2026-01-01T13:00:00+00:00',4,2,-2,'a','cms',1,6),
                ('b','2026-01-01T12:00:00+00:00','2026-01-03T00:00:00+00:00',4,2,-2,'b','cms',1,6),
                ('c','2026-01-01T12:00:00+00:00','2026-01-03T13:00:00+00:00',4,0,-4,'c','cms',1,6),
                ('d','2026-01-03T12:00:00+00:00','2026-01-03T13:00:00+00:00',4,1,-3,'unseen','cms',1,6),
                ('e','2026-01-03T12:00:00+00:00','2026-01-03T13:00:00+00:00',4,0,-4,'unseen','cms',1,6),
                ('f','2026-01-05T12:00:00+00:00','2026-01-05T13:00:00+00:00',4,2,-2,'test','cms',1,6),
            ]
            rows = [(*row, None if row[0] == 'c' else 'SRC', 'DST') for row in rows]
            con.executemany('INSERT INTO flows VALUES (?,?,?,?,?,?,?,?,?,?,?,?)', rows)
            output = str(dataset / 'flows.parquet').replace("'", "''")
            con.execute(f"COPY flows TO '{output}' (FORMAT PARQUET)")
            con.close()
            (dataset / 'splits.json').write_text(json.dumps({
                'train_end_inclusive':'2026-01-02T00:00:00+00:00',
                'validation_end_inclusive':'2026-01-04T00:00:00+00:00'}))
            cmd = [sys.executable, str(SCRIPT), '--dataset-dir', str(dataset), '--output-dir', str(result),
                   '--fit-rows', '10', '--train-rows', '10', '--validation-rows', '10',
                   '--batch-size', '2', '--hash-threshold', '1000']
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            summary = json.loads((result / 'preparation.json').read_text())
            self.assertEqual(summary['counts'], {'train_ssl':3, 'train':1, 'validation':1})
            self.assertEqual(summary['candidate_eligibility']['train']['reasons'],
                             {'kept': 1, 'end_after_cutoff': 1, 'zero_end_rtt': 1})
            self.assertEqual(summary['candidate_eligibility']['validation']['reasons'],
                             {'kept': 1, 'zero_end_rtt': 1})
            with (result / 'train_eligibility_by_site_application.csv').open() as stream:
                grouped = list(csv.DictReader(stream))
            src_zero = next(r for r in grouped if r['site_side'] == 'src' and r['reason'] == 'zero_end_rtt')
            self.assertEqual((src_zero['site_is_null'], src_zero['application'], src_zero['rows']), ('True', 'c', '1'))
            self.assertEqual(sum(int(r['rows']) for r in grouped if r['site_side'] == 'dst'), 3)
            features = pq.read_table(result / 'validation_features.parquet').to_pydict()
            targets = pq.read_table(result / 'validation_targets.parquet').to_pydict()
            self.assertEqual(set(features), {'row_id','x_num','x_cat'})
            self.assertEqual(features['row_id'], targets['row_id'])
            self.assertEqual(targets['y'], [-3.0])
            self.assertEqual(features['x_cat'][0][0], 1)
            result2 = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(result2.returncode, 0)
            self.assertIn('already exist', result2.stderr)

    def test_candidate_limit_is_applied_before_label_filters(self):
        sys.path.insert(0, str(SCRIPT.parent))
        from processing.streaming_flows import iter_labeled_candidates
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp)
            con = duckdb.connect()
            con.execute('''CREATE TABLE flows (flow_id VARCHAR, flow_start VARCHAR, flow_end VARCHAR,
                start_rtt DOUBLE, end_rtt DOUBLE, delta_rtt DOUBLE, "meta.application" VARCHAR,
                "meta.experiment_name" VARCHAR, "meta.activity_id" BIGINT, "meta.ip_version" BIGINT,
                "meta.cric.src.name" VARCHAR, "meta.cric.dst.name" VARCHAR)''')
            con.executemany('INSERT INTO flows VALUES (?,?,?,?,?,?,?,?,?,?,?,?)', [
                ('first','2026-01-01T12:00:00Z','2026-01-03T00:00:00Z',4,0,-4,'a','x',1,4,'SRC','DST'),
                ('second','2026-01-01T12:00:00Z','2026-01-01T11:00:00Z',4,3,-1,'a','x',1,4,'SRC','DST'),
                ('third','2026-01-01T12:00:00Z','2026-01-01T13:00:00Z',4,3,-1,'a','x',1,4,'SRC','DST'),
            ])
            con.execute(f"COPY flows TO '{dataset / 'flows.parquet'}' (FORMAT PARQUET)")
            con.close()
            (dataset / 'splits.json').write_text(json.dumps({
                'train_end_inclusive':'2026-01-02T00:00:00Z',
                'validation_end_inclusive':'2026-01-04T00:00:00Z'}))
            batch = list(iter_labeled_candidates(dataset, 'train', 4, max_rows=2, hash_threshold=1000))
            self.assertEqual(batch[0][2], ['zero_end_rtt', 'invalid_end_time'])
            self.assertEqual(len(batch[0][0]), 2)


if __name__ == '__main__':
    unittest.main()
