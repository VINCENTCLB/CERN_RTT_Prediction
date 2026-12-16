import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


from processing.prepared_files import new_pair_metadata
from experiments.tiny_jepa.preprocessor import FlowPreprocessor
from experiments.tiny_jepa import run as runner

ROOT = Path(__file__).resolve().parents[1]


class RunTinyTests(unittest.TestCase):
    def test_training_and_row_alignment(self):
        rows = [{'flow_start': f'2026-01-01T{(i % 23):02d}:00:00+00:00',
                 'start_rtt': float(i + 1), 'meta.application': 'example',
                 'meta.experiment_name': 'cms', 'meta.activity_id': 1,
                 'meta.ip_version': 6} for i in range(24)]
        prep = FlowPreprocessor().fit(rows[:16])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, out = root / 'processed', root / 'output'
            data.mkdir()
            prep.save(data / 'preprocessor.json')

            pairs = {name: new_pair_metadata(name) for name in ("train_ssl", "train", "validation")}

            def features(name, subset):
                transformed = prep.transform(subset)
                table = pa.table({'row_id': pa.array(range(len(subset)), type=pa.int64()),
                                  'x_num': pa.array(transformed['x_num'].tolist(), type=pa.list_(pa.float32(), 6)),
                                  'x_cat': pa.array(transformed['x_cat'].tolist(), type=pa.list_(pa.int64(), 4))})
                tags = pairs[name.removesuffix("_features.parquet")]
                pq.write_table(table.replace_schema_metadata(tags), data / name)

            def targets(name, size, reverse=False):
                indices = list(range(size))
                if reverse:
                    indices.reverse()
                pq.write_table(pa.table({'row_id': pa.array(indices, type=pa.int64()),
                                         'y': pa.array([float(i % 5 - 2) for i in indices], type=pa.float64())},
                                        metadata=pairs[name.removesuffix('_targets.parquet')]), data / name)

            features('train_ssl_features.parquet', rows)
            features('train_features.parquet', rows[:16])
            features('validation_features.parquet', rows[16:])
            targets('train_targets.parquet', 16)
            targets('validation_targets.parquet', 8)
            cmd = [sys.executable, '-m', 'experiments.tiny_jepa.run', '--data-dir', str(data),
                   '--output-dir', str(out), '--epochs', '1', '--head-epochs', '1',
                   '--batch-size', '8', '--save-model']
            subprocess.run(cmd, check=True, capture_output=True, text=True, cwd=ROOT)
            results = json.loads((out / 'results.json').read_text())
            self.assertEqual(results['rows'], {'train_ssl': 24, 'train_labeled': 16, 'validation_labeled': 8})
            self.assertTrue(np.isfinite(results['validation']['frozen_jepa_probe']['mae']))
            self.assertTrue((out / 'tiny_jepa.pt').exists())

            targets('validation_targets.parquet', 8, reverse=True)
            with self.assertRaisesRegex(ValueError, 'do not align'):
                list(runner.read_labeled(data / 'validation_features.parquet', data / 'validation_targets.parquet',
                                         8, 6, prep.category_cardinalities))


if __name__ == '__main__':
    unittest.main()
