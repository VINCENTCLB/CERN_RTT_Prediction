import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from processing.batches import LabeledBatches
from processing.prepared_files import new_pair_metadata


@pytest.fixture
def prepared(tmp_path):
    metadata = new_pair_metadata("train")
    row_ids = pa.array(range(7), type=pa.int64())
    numbers = pa.FixedSizeListArray.from_arrays(pa.array(range(7), type=pa.float32()), 1)
    categories = pa.FixedSizeListArray.from_arrays(pa.array([0] * 7, type=pa.int64()), 1)
    features = pa.table({"row_id": row_ids, "x_num": numbers, "x_cat": categories})
    targets = pa.table({"row_id": row_ids, "y": pa.array(range(7), type=pa.float64())})
    for kind, table in (("features", features), ("targets", targets)):
        pq.write_table(
            table.replace_schema_metadata(metadata),
            tmp_path / f"train_{kind}.parquet",
            row_group_size=3,
        )
    return tmp_path


def test_labeled_batches_preserve_alignment_and_row_group_tails(prepared):
    reader = LabeledBatches(prepared, "train", 1, [1])
    try:
        batches = list(reader.batches(2, shuffle=True, seed=12))
        assert reader.count == 7
        assert len(batches) == reader.batch_count(2) == 5
        assert sorted(len(y) for _, _, y in batches) == [1, 1, 1, 2, 2]
        assert sorted(np.concatenate([y for _, _, y in batches])) == list(range(7))
        for x_num, x_cat, y in batches:
            np.testing.assert_array_equal(x_num.numpy()[:, 0], y)
            assert y.dtype == np.float64
            assert x_cat.shape == x_num.shape
        repeated = list(reader.batches(2, shuffle=True, seed=12))
        assert [y.tolist() for _, _, y in batches] == [y.tolist() for _, _, y in repeated]
    finally:
        reader.close()


def test_feature_only_batches_do_not_open_targets(prepared):
    (prepared / "train_targets.parquet").unlink()
    reader = LabeledBatches(prepared, "train", 1, [1], include_targets=False)
    try:
        batches = list(reader.batches(2))
        assert [len(x_num) for x_num, _, _ in batches] == [2, 1, 2, 1, 1]
        assert all(y is None for _, _, y in batches)
    finally:
        reader.close()


def test_invalid_target_schema_closes_both_files(prepared, monkeypatch):
    path = prepared / "train_targets.parquet"
    targets = pq.read_table(path)
    wrong_schema = targets.set_column(1, "y", targets["y"].cast(pa.float32()))
    pq.write_table(wrong_schema, path, row_group_size=3)
    parquet_file = pq.ParquetFile
    opened = []

    def record_file(path):
        opened.append(parquet_file(path))
        return opened[-1]

    monkeypatch.setattr(pq, "ParquetFile", record_file)
    with pytest.raises(ValueError, match="Prepared target schema"):
        LabeledBatches(prepared, "train", 1, [1])
    assert len(opened) == 2
    assert all(file.closed for file in opened)
