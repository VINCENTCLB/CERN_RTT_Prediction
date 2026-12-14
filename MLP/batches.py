"""Read matched feature and target batches from Parquet files."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch


class LabeledBatches:
    def __init__(self, directory, split, num_features, category_sizes):
        """Open the feature and target files and check that their rows match."""
        self.features = pq.ParquetFile(directory / f"{split}_features.parquet")
        self.targets = pq.ParquetFile(directory / f"{split}_targets.parquet")
        self.num_features = num_features
        self.category_sizes = category_sizes
        if self.features.metadata.num_rows != self.targets.metadata.num_rows:
            raise ValueError("Feature and target row counts differ")
        if self.features.num_row_groups != self.targets.num_row_groups:
            raise ValueError("Feature and target row groups differ")
        feature_schema = self.features.schema_arrow
        target_schema = self.targets.schema_arrow
        feature_metadata = feature_schema.metadata or {}
        target_metadata = target_schema.metadata or {}
        pair_id = feature_metadata.get(b"pair_id")
        if not pair_id or pair_id != target_metadata.get(b"pair_id"):
            raise ValueError(
                "Feature and target files have different or missing pair IDs; prepare them again"
            )
        if (
            feature_metadata.get(b"split") != split.encode()
            or target_metadata.get(b"split") != split.encode()
        ):
            raise ValueError("Prepared split does not match requested split")
        if (feature_schema.field("row_id").type != pa.int64()
                or feature_schema.field("x_num").type != pa.list_(pa.float32(), num_features)
                or feature_schema.field("x_cat").type != pa.list_(pa.int64(), len(category_sizes))
                or target_schema.field("row_id").type != pa.int64()
                or target_schema.field("y").type != pa.float64()):
            raise ValueError("Prepared feature or target schema does not match preprocessing")
        self.count = self.features.metadata.num_rows

    def close(self):
        """Close the feature and target files."""
        self.features.close()
        self.targets.close()

    def batches(self, batch_size, shuffle=False, seed=42):
        """Read matched rows in batches and shuffle them when requested."""
        groups = np.arange(self.features.num_row_groups)
        random = np.random.default_rng(seed)
        if shuffle:
            random.shuffle(groups)
        for group in groups:
            feature = self.features.read_row_group(int(group))
            target = self.targets.read_row_group(int(group))
            feature_ids = feature.column("row_id").to_numpy()
            target_ids = target.column("row_id").to_numpy()
            if not np.array_equal(feature_ids, target_ids):
                raise ValueError("Feature and target row IDs differ")
            numbers = feature.column("x_num").combine_chunks().values.to_numpy()
            numbers = numbers.reshape(-1, self.num_features)
            categories = feature.column("x_cat").combine_chunks().values.to_numpy()
            categories = categories.reshape(-1, len(self.category_sizes))
            labels = target.column("y").to_numpy()
            if not np.isfinite(numbers).all() or not np.isfinite(labels).all():
                raise ValueError("Non-finite feature or target")
            for index, size in enumerate(self.category_sizes):
                if np.any(categories[:, index] < 0) or np.any(categories[:, index] >= size):
                    raise ValueError("Category outside training vocabulary")
            order = np.arange(len(labels))
            if shuffle:
                random.shuffle(order)
            for start in range(0, len(order), batch_size):
                selected = order[start:start + batch_size]
                x_num = torch.from_numpy(numbers[selected].copy())
                x_cat = torch.from_numpy(categories[selected].copy())
                yield x_num, x_cat, labels[selected]
