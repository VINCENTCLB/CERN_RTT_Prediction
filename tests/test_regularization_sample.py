import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from MLP.experiments.regularization import TRIALS, aggregate_seeds
from processing.preprocessor import FullPreprocessor


ROOT = Path(__file__).resolve().parents[1]


class RegularizationSampleTests(unittest.TestCase):
    def test_three_seed_average_uses_each_seeds_best_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for seed in (42, 43, 44):
                path = root / f"seed_{seed}"
                path.mkdir()
                value = float(seed - 40)
                summary = {"model_seed": seed, "ipv4_prefix": 16, "ipv6_prefix": 24,
                           "train_rows": 4, "validation_rows": 4, "epochs": 1,
                           "best": {name: {"validation_mae": value}
                                    for name, _, _ in TRIALS}}
                (path / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
                with (path / "regularization_trials.csv").open("w", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow(("trial", "epoch", "train_mae", "validation_mae",
                                     "validation_rmse"))
                    for name, _, _ in TRIALS:
                        writer.writerow((name, 1, value, value, value))
            result = aggregate_seeds(root)
            self.assertEqual(result["results"]["none"]["mean_best_validation_mae"], 3.0)
            self.assertTrue((root / "regularization_trials.png").is_file())

    def test_command_uses_one_prefix_pair_and_all_six_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample_dir = root / "sample"
            prepared_dir = root / "prepared"
            sample_dir.mkdir()
            prepared_dir.mkdir()
            frame = pd.DataFrame({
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
            command = [sys.executable, "-m", "MLP.experiments.regularization",
                       "--sample-dir", str(sample_dir), "--preprocessor-dir", str(prepared_dir),
                       "--output-dir", str(output), "--epochs", "1"]
            result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual((summary["ipv4_prefix"], summary["ipv6_prefix"]), (16, 24))
            self.assertEqual(set(summary["best"]), {name for name, _, _ in TRIALS})
            with (output / "regularization_trials.csv").open(newline="") as file:
                self.assertEqual(len(list(csv.DictReader(file))), len(TRIALS))
            self.assertTrue((output / "regularization_trials.png").is_file())
            repeated = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
            self.assertNotEqual(repeated.returncode, 0)
            self.assertIn("new output directory", repeated.stderr)


if __name__ == "__main__":
    unittest.main()
