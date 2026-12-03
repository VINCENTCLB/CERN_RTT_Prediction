"""Select labeled flows with raw IP addresses for sample runs."""

import argparse
import json
from pathlib import Path

import duckdb


def prepare_sample(dataset_dir, output_dir, train_rows, validation_rows, threshold=20, seed=42):
    """Save eligible train and validation flows with their raw IP addresses."""
    if output_dir.exists():
        raise ValueError("Choose a new output directory")
    output_dir.mkdir(parents=True)
    splits = json.loads((dataset_dir / "splits.json").read_text(encoding="utf-8"))
    train_end = splits["train_end_inclusive"]
    validation_end = splits["validation_end_inclusive"]
    source = str((dataset_dir / "flows.parquet").resolve()).replace("'", "''")
    connection = duckdb.connect()
    connection.execute("SET TimeZone='UTC'")
    counts = {}
    try:
        for split, limit, split_seed in (("train", train_rows, seed),
                                         ("validation", validation_rows, seed + 1)):
            if split == "train":
                window = (f"start_time <= TIMESTAMPTZ '{train_end}' "
                          f"AND end_time <= TIMESTAMPTZ '{train_end}'")
            else:
                window = (f"start_time > TIMESTAMPTZ '{train_end}' "
                          f"AND start_time <= TIMESTAMPTZ '{validation_end}' "
                          f"AND end_time <= TIMESTAMPTZ '{validation_end}'")
            target = str((output_dir / f"{split}.parquet").resolve()).replace("'", "''")
            connection.execute(f"""
                COPY (
                    WITH candidates AS (
                        SELECT *, try_cast(flow_start AS TIMESTAMPTZ) AS start_time,
                               try_cast(flow_end AS TIMESTAMPTZ) AS end_time
                        FROM read_parquet('{source}')
                        WHERE hash(flow_id, flow_start, {split_seed}) % 1000 < {threshold}
                    )
                    SELECT flow_id, flow_start, start_rtt, delta_rtt,
                           "meta.src_ip", "meta.dst_ip", "meta.src_port", "meta.dst_port",
                           "meta.cric.src.name", "meta.cric.dst.name",
                           "meta.cric.src.asn", "meta.cric.dst.asn",
                           "meta.application", "meta.experiment_name",
                           "meta.activity_id", "meta.ip_version", "meta.syslog.hostname"
                    FROM candidates
                    WHERE {window} AND end_time >= start_time
                      AND end_rtt <> 0 AND isfinite(end_rtt) AND isfinite(delta_rtt)
                    ORDER BY hash(flow_id, flow_start, {split_seed}), flow_start, flow_id
                    LIMIT {limit}
                ) TO '{target}' (FORMAT PARQUET)
            """)
            counts[split] = connection.execute(
                "SELECT count(*) FROM read_parquet(?)", [str(output_dir / f"{split}.parquet")]
            ).fetchone()[0]
            if counts[split] != limit:
                raise ValueError(f"Only {counts[split]} eligible {split} rows; need {limit}")
    finally:
        connection.close()
    summary = {"counts": counts, "sampling": "DuckDB hash filter and order",
               "hash_threshold_per_1000": threshold, "train_seed": seed,
               "validation_seed": seed + 1,
               "label_rule": "Nonzero finite end RTT and delta RTT; end by split cutoff"}
    (output_dir / "sample.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    """Read command options and build the shared sample."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-rows", type=int, default=300000)
    parser.add_argument("--validation-rows", type=int, default=92413)
    parser.add_argument("--hash-threshold", type=int, default=20)
    args = parser.parse_args()
    if min(args.train_rows, args.validation_rows) < 1 or not 1 <= args.hash_threshold <= 1000:
        parser.error("Row limits must be positive and hash threshold must be in 1..1000")
    dataset_dir = args.dataset_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir == dataset_dir or dataset_dir in output_dir.parents:
        parser.error("Choose an output directory outside the source dataset")
    print(json.dumps(prepare_sample(dataset_dir, output_dir, args.train_rows,
                                    args.validation_rows, args.hash_threshold), indent=2))


if __name__ == "__main__":
    main()
