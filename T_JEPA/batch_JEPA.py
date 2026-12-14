from pathlib import Path
from uuid import uuid4

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch


def new_pair_metadata(split):
    """Give both files from one preparation and split the same identifier."""
    return {b"pair_id": uuid4().hex.encode(), b"split": split.encode()}


def check_labeled_pair(split, features, targets):
    """Validate two Parquet file footers before reading any rows."""
    feature_tags = features.metadata or {}
    target_tags = targets.metadata or {}
    pair_id = feature_tags.get(b"pair_id")
    if not pair_id or pair_id != target_tags.get(b"pair_id"):
        raise ValueError(
            f"{split} features and targets have different or missing pair IDs. Prepare them again."
        )
    expected_split = split.encode()
    if feature_tags.get(b"split") != expected_split or target_tags.get(b"split") != expected_split:
        raise ValueError(f"Expected both prepared files to belong to the {split} split.")
    if features.num_rows != targets.num_rows:
        raise ValueError("Feature and target row counts differ")
    if features.num_row_groups != targets.num_row_groups:
        raise ValueError("Feature and target row groups differ")


class LabeledBatches:
    def __init__(self, directory, split, num_features, category_sizes, include_targets=True):
        """Open feature (and optionally target) files and check that their rows match."""
        directory = Path(directory)
        self.include_targets = include_targets
        self.features = pq.ParquetFile(directory / f"{split}_features.parquet")
        self.num_features = num_features
        self.category_sizes = category_sizes

        feature_schema = self.features.schema_arrow
        if (
            feature_schema.field("row_id").type != pa.int64()
            or feature_schema.field("x_num").type != pa.list_(pa.float32(), num_features)
            or feature_schema.field("x_cat").type != pa.list_(pa.int64(), len(category_sizes))
        ):
            raise ValueError("Prepared feature schema does not match preprocessing")

        if include_targets:
            self.targets = pq.ParquetFile(directory / f"{split}_targets.parquet")
            try:
                check_labeled_pair(split, self.features.metadata, self.targets.metadata)
            except ValueError:
                self.close()
                raise
            target_schema = self.targets.schema_arrow
            if (
                target_schema.field("row_id").type != pa.int64()
                or target_schema.field("y").type != pa.float64()
            ):
                raise ValueError("Prepared target schema does not match preprocessing")
        else:
            self.targets = None

        self.count = self.features.metadata.num_rows

    def close(self):
        """Close the feature and (if open) target files."""
        self.features.close()
        if self.targets is not None:
            self.targets.close()

    def batches(self, batch_size, shuffle=False, seed=42):
        """Read matched rows in batches and shuffle them when requested."""
        groups = np.arange(self.features.num_row_groups)
        random = np.random.default_rng(seed)
        if shuffle:
            random.shuffle(groups)

        for group in groups:
            feature = self.features.read_row_group(int(group))
            n_rows = feature.num_rows
            if n_rows == 0:
                continue

            if self.targets is not None:
                target = self.targets.read_row_group(int(group))
                feature_ids = feature.column("row_id").to_numpy()
                target_ids = target.column("row_id").to_numpy()
                if not np.array_equal(feature_ids, target_ids):
                    raise ValueError("Feature and target row IDs differ")
                labels = target.column("y").to_numpy()
                if not np.isfinite(labels).all():
                    raise ValueError("Non-finite target")
            else:
                labels = None

            numbers = feature.column("x_num").combine_chunks().values.to_numpy()
            numbers = numbers.reshape(-1, self.num_features)
            categories = feature.column("x_cat").combine_chunks().values.to_numpy()
            categories = categories.reshape(-1, len(self.category_sizes))

            if not np.isfinite(numbers).all():
                raise ValueError("Non-finite feature")
            for index, size in enumerate(self.category_sizes):
                if np.any(categories[:, index] < 0) or np.any(categories[:, index] >= size):
                    raise ValueError("Category outside training vocabulary")

            order = np.arange(n_rows)
            if shuffle:
                random.shuffle(order)

            for start in range(0, len(order), batch_size):
                selected = order[start : start + batch_size]
                x_num = torch.from_numpy(numbers[selected].copy())
                x_cat = torch.from_numpy(categories[selected].copy())
                batch_y = labels[selected] if labels is not None else None
                yield x_num, x_cat, batch_y
