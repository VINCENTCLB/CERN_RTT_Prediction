"""Prepare every eligible flow for the full MLP baseline."""

import argparse
import json
import uuid
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from processing.feature_builder import FeatureBuilder
from processing.preprocessor import FullPreprocessor


class FullDataPreparation:
    def __init__(self, dataset_dir, output_dir):
        """Set the source and output directories for full data preparation."""
        self.dataset_dir = dataset_dir
        self.output_dir = output_dir

    def write_batch(self, frame, preprocessor, count, feature_writer, target_writer):
        """Write matched feature and target rows for one batch."""
        numbers, categories = preprocessor.transform(frame)
        ids = pa.array(np.arange(count, count + len(frame), dtype=np.int64))
        numeric = pa.FixedSizeListArray.from_arrays(
            pa.array(numbers.reshape(-1)), len(preprocessor.numeric_columns)
        )
        categorical = pa.FixedSizeListArray.from_arrays(
            pa.array(categories.reshape(-1)), len(preprocessor.category_columns)
        )
        feature_writer.write_table(pa.table({
            "row_id": ids, "x_num": numeric, "x_cat": categorical,
        }))
        target_writer.write_table(pa.table({
            "row_id": ids, "y": pa.array(frame["delta_rtt"], type=pa.float64()),
        }))
        return count + len(frame)

    def write_splits(self, source, preprocessor):
        """Write prepared train, validation, and test files from the source."""
        splits = ("train", "validation", "test")
        feature_schema = pa.schema([
            ("row_id", pa.int64()),
            ("x_num", pa.list_(pa.float32(), len(preprocessor.numeric_columns))),
            ("x_cat", pa.list_(pa.int64(), len(preprocessor.category_columns))),
        ])
        target_schema = pa.schema([("row_id", pa.int64()), ("y", pa.float64())])
        writers = {}
        counts = {split: 0 for split in splits}
        try:
            for split in splits:
                feature_path = self.output_dir / f"{split}_features.parquet"
                target_path = self.output_dir / f"{split}_targets.parquet"
                pair_metadata = {
                    b"pair_id": uuid.uuid4().hex.encode(),
                    b"split": split.encode(),
                }
                writers[split] = (
                    pq.ParquetWriter(
                        feature_path, feature_schema.with_metadata(pair_metadata)
                    ),
                    pq.ParquetWriter(
                        target_path, target_schema.with_metadata(pair_metadata)
                    ),
                )
            reader = pq.ParquetFile(source)
            try:
                total = 0
                next_report = 1_000_000
                for batch in reader.iter_batches(batch_size=65536):
                    frame = batch.to_pandas()
                    for split in splits:
                        selected = frame[frame["split"] == split]
                        if len(selected):
                            feature_writer, target_writer = writers[split]
                            counts[split] = self.write_batch(
                                selected, preprocessor, counts[split],
                                feature_writer, target_writer,
                            )
                    total += len(frame)
                    if total >= next_report:
                        print("prepared", total, flush=True)
                        next_report += 1_000_000
            finally:
                reader.close()
        finally:
            for feature_writer, target_writer in writers.values():
                feature_writer.close()
                target_writer.close()
        return counts

    def run(self):
        """Build all eligible data and check the number of rows in each split."""
        if self.dataset_dir.name != "student_dataset":
            raise ValueError("dataset-dir must point to the student_dataset directory")
        if self.output_dir.exists() and any(self.output_dir.iterdir()):
            raise ValueError("Output directory is not empty")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        source = self.output_dir / "source.parquet"
        builder = FeatureBuilder(self.dataset_dir.parent)
        builder.build(output=source, eligible_only=True)
        builder.data.con.close()
        preprocessor = FullPreprocessor()
        preprocessor.fit(source)
        preprocessor.save(self.output_dir / "preprocessor.json")

        connection = duckdb.connect()
        expected = connection.execute(
            "SELECT split, count(*) FROM read_parquet(?) GROUP BY split", [str(source)]
        ).fetchall()
        source_counts = dict(expected)
        counts = self.write_splits(source, preprocessor)
        for split in ("train", "validation", "test"):
            if counts[split] == 0 or counts[split] != source_counts.get(split):
                raise ValueError(f"Prepared row count does not match eligible {split} rows")
            print(split, counts[split])
        connection.close()
        summary = {
            "counts": counts,
            "numeric_columns": preprocessor.numeric_columns,
            "category_columns": preprocessor.category_columns,
            "label_rule": "Nonzero finite end RTT and delta RTT; end by split cutoff for train and validation; all released test labels",
        }
        (self.output_dir / "preparation.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )


def main():
    """Read command options and start full data preparation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    dataset_dir = args.dataset_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir == dataset_dir or dataset_dir in output_dir.parents:
        parser.error("Choose an output directory outside the source dataset")
    FullDataPreparation(dataset_dir, output_dir).run()


if __name__ == "__main__":
    main()
