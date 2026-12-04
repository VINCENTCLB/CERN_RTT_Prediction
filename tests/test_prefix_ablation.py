import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from MLP.experiments.prefix_ablation import PREFIX_PAIRS
from MLP.experiments.sample import encode_prefixes
from processing.preprocessor import FullPreprocessor


ROOT = Path(__file__).resolve().parents[1]


class PrefixAblationTests(unittest.TestCase):
    def test_prefix_vocabulary_uses_training_rows_only(self):
        train = pd.DataFrame({"meta.src_ip": ["192.0.2.1"],
                              "meta.dst_ip": ["2001:db8::1"]})
        validation = pd.DataFrame({"meta.src_ip": ["192.0.2.2"],
                                   "meta.dst_ip": ["2001:db8::2"]})
        _, narrow, _ = encode_prefixes(train, validation, 32, 48)
        _, network, _ = encode_prefixes(train, validation, 24, 48)
        self.assertEqual(narrow[0][0], 1)
        self.assertGreaterEqual(network[0][0], 2)

    def test_command_trains_only_requested_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample_dir = root / "sample"
            prepared_dir = root / "prepared"
            sample_dir.mkdir()
            prepared_dir.mkdir()
            frame = pd.DataFrame({
                "flow_id": ["a", "b", "c", "d"],
                "flow_start": ["2026-01-01T12:00:00Z"] * 4,
                "start_rtt": [1.0, 2.0, 3.0, 4.0],
                "delta_rtt": [1.0, 2.0, 3.0, 4.0],
                "meta.src_ip": ["192.0.2.1", "2001:db8::1", "192.0.2.2", "2001:db8::2"],
                "meta.dst_ip": ["2001:db8::1", "192.0.2.1", "2001:db8::2", "192.0.2.2"],
                "meta.src_port": [1000] * 4,
                "meta.dst_port": [2000] * 4,
                "meta.cric.src.name": ["src"] * 4,
                "meta.cric.dst.name": ["dst"] * 4,
                "meta.cric.src.asn": [1] * 4,
                "meta.cric.dst.asn": [2] * 4,
                "meta.application": ["app"] * 4,
                "meta.experiment_name": ["exp"] * 4,
                "meta.activity_id": [3] * 4,
                "meta.ip_version": [4, 6, 4, 6],
                "meta.syslog.hostname": ["host"] * 4,
            })
            frame.to_parquet(sample_dir / "train.parquet", index=False)
            frame.to_parquet(sample_dir / "validation.parquet", index=False)
            preprocessor = FullPreprocessor()
            preprocessor.medians = [0.0] * 8
            preprocessor.scales = [1.0] * 8
            preprocessor.vocabularies = {name: {} for name in preprocessor.category_columns}
            preprocessor.vocabularies["meta.ip_version"] = {"4": 2, "6": 3}
            preprocessor.target_center = 0.0
            preprocessor.target_scale = 1.0
            preprocessor.save(prepared_dir / "preprocessor.json")
            output = root / "results"
            result = subprocess.run([
                sys.executable, "-m", "MLP.experiments.prefix_ablation",
                "--sample-dir", str(sample_dir), "--preprocessor-dir", str(prepared_dir),
                "--output-dir", str(output), "--epochs", "1",
            ], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["prefix_pairs"], [list(pair) for pair in PREFIX_PAIRS])
            self.assertEqual(len(summary["best"]), 7)
            self.assertTrue((output / "curves.png").is_file())


if __name__ == "__main__":
    unittest.main()
