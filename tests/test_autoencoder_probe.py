"""A probe can be selected before any test files exist."""

import hashlib
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from autoencoder.model import MaskedAutoencoder
from autoencoder.probe import evaluate, train
from processing.preprocessor import FullPreprocessor


class ProbeTests(unittest.TestCase):
    def test_late_test_split_and_frozen_encoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            prep = FullPreprocessor()
            prep.vocabularies = {name: {} for name in prep.category_columns}
            prep.target_center, prep.target_scale = 8.0, 3.0
            metadata = data / "preprocessor.json"
            prep.save(metadata)
            n_num, n_cat = len(prep.numeric_columns), len(prep.category_columns)
            features = pa.table(
                {
                    "row_id": [0, 1, 2],
                    "x_num": pa.array(
                        [[v] * n_num for v in range(3)],
                        type=pa.list_(pa.float32(), n_num),
                    ),
                    "x_cat": pa.array(
                        [[0] * n_cat] * 3, type=pa.list_(pa.int64(), n_cat)
                    ),
                }
            )
            labels = pa.table({"row_id": [0, 1, 2], "y": [4.0, 9.0, 12.0]})
            for split in ("train", "validation"):
                pq.write_table(features, data / f"{split}_features.parquet")
                pq.write_table(labels, data / f"{split}_targets.parquet")

            kwargs = {
                "category_sizes": prep.category_sizes(),
                "num_numeric": n_num,
                "embed_dim": 8,
                "num_heads": 2,
                "depth": 1,
                "hidden_width": 8,
            }
            initial = MaskedAutoencoder(**kwargs).state_dict()
            pretrained, output = data / "pretrained.pt", data / "output"
            torch.save(
                {
                    "model": initial,
                    "model_kwargs": kwargs,
                    "seed": 17,
                    "preprocessor_hash": hashlib.sha256(
                        metadata.read_bytes()
                    ).hexdigest(),
                },
                pretrained,
            )
            config = {
                "lr": 0.001,
                "weight_decay": 0,
                "hidden_width": 8,
                "batch_size": 2,
                "epochs": 3,
                "patience": 1,
            }
            metrics = train(data, pretrained, output, config, 17, "cpu")
            self.assertEqual(metrics["mae"], min(x["mae"] for x in metrics["history"]))
            best = output / "best.pt"
            selected = torch.load(best, map_location="cpu", weights_only=True)
            for key, value in initial.items():
                self.assertTrue(torch.equal(value, selected["model"][key]))

            later = data / "later"
            later.mkdir()
            prep.save(later / "preprocessor.json")
            pq.write_table(features, later / "test_features.parquet")
            pq.write_table(labels, later / "test_targets.parquet")
            scores = evaluate(later, best, "test", "cpu")
            self.assertEqual(scores["rows"], 3)
            for key in ("mae", "rmse"):
                self.assertAlmostEqual(scores[key], metrics[key])
            prep.target_center = 999
            prep.save(later / "preprocessor.json")
            with self.assertRaisesRegex(ValueError, "preprocessing metadata"):
                evaluate(later, best, "test", "cpu")
