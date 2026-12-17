"""Read feature batches from prepared Parquet files."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from processing.prepared_files import check_split


def feature_batch(batch, num_features, cardinalities):
    if set(batch.schema.names) != {"row_id", "x_num", "x_cat"}:
        raise ValueError("Feature file must contain only row_id, x_num and x_cat")
    num_type = batch.schema.field("x_num").type
    cat_type = batch.schema.field("x_cat").type
    if (
        batch.schema.field("row_id").type != pa.int64()
        or not pa.types.is_fixed_size_list(num_type)
        or num_type.list_size != num_features
        or num_type.value_type != pa.float32()
        or not pa.types.is_fixed_size_list(cat_type)
        or cat_type.list_size != len(cardinalities)
        or cat_type.value_type != pa.int64()
    ):
        raise ValueError("Feature file types do not match the preprocessing schema")
    row_ids = batch.column("row_id")
    if row_ids.null_count:
        raise ValueError("Missing row_id")

    def matrix(name):
        column = batch.column(name)
        values = column.flatten()
        if column.null_count or values.null_count:
            raise ValueError("Feature arrays must contain only numeric values")
        return values.to_numpy(zero_copy_only=False, writable=True).reshape(
            batch.num_rows, column.type.list_size
        )

    numbers, categories = matrix("x_num"), matrix("x_cat")
    if not np.isfinite(numbers).all():
        raise ValueError("Non-finite numerical feature")
    for i, cardinality in enumerate(cardinalities):
        if np.any(categories[:, i] < 0) or np.any(categories[:, i] >= cardinality):
            raise ValueError("Categorical ID is outside the training vocabulary")
    return row_ids.to_numpy(), torch.from_numpy(numbers), torch.from_numpy(categories)


def read_features(path, batch_size, num_features, cardinalities):
    if batch_size <= 0:
        raise ValueError("Expected a positive batch size")
    split = Path(path).name.removesuffix("_features.parquet")
    with pq.ParquetFile(path) as features:
        check_split(split, features.metadata)
        # Amortize decoding and validation without changing optimizer batch boundaries.
        block_size = batch_size * max(1, 65536 // batch_size)
        for batch in features.iter_batches(batch_size=block_size):
            ids, numbers, categories = feature_batch(batch, num_features, cardinalities)
            for start in range(0, batch.num_rows, batch_size):
                rows = slice(start, start + batch_size)
                yield ids[rows], numbers[rows], categories[rows]
