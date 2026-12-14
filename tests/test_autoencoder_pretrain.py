import hashlib
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from autoencoder.pretrain import train
from processing.prepared_files import new_pair_metadata
from processing.preprocessor import FullPreprocessor


class FeatureOnlyTest(unittest.TestCase):
    def test_pretraining_without_labels_or_test_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prep = FullPreprocessor()
            prep.vocabularies = {key: {} for key in prep.category_columns}
            prep.target_center, prep.target_scale = 0.0, 1.0
            state = root / "preprocessor.json"
            prep.save(state)
            n, c = len(prep.numeric_columns), len(prep.category_columns)
            features = pa.table(
                {
                    "row_id": [1, 2, 3],
                    "x_num": pa.array(
                        [[0.0] * n, [1.0] * n, [-1.0] * n],
                        type=pa.list_(pa.float32(), n),
                    ),
                    "x_cat": pa.array([[0] * c] * 3, type=pa.list_(pa.int64(), c)),
                }
            )
            for split in ("train", "validation"):
                pq.write_table(features.replace_schema_metadata(new_pair_metadata(split)),
                               root / f"{split}_features.parquet")
            config = {
                "epochs": 1,
                "batch_size": 2,
                "embed_dim": 8,
                "num_heads": 2,
                "depth": 1,
                "hidden_width": 8,
                "mask_ratio": 0.3,
                "lr": 0.001,
                "weight_decay": 0,
            }
            result = train(root, root / "run", config, 42, "cpu")
            saved = torch.load(result, map_location="cpu", weights_only=True)
            self.assertEqual(
                saved["preprocessor_hash"],
                hashlib.sha256(state.read_bytes()).hexdigest(),
            )
            self.assertEqual(
                saved["model_kwargs"]["category_sizes"], prep.category_sizes()
            )
            with self.assertRaises(FileExistsError):
                train(root, root / "run", config, 42, "cpu")
