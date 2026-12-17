"""Select labeled flows with raw IP addresses for sample runs."""

import argparse
import json
from pathlib import Path

from processing.prepare_sample import prepare_sample


def main():
    """Read command options and build the shared sample."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-rows", type=int, default=300000)
    parser.add_argument("--validation-rows", type=int, default=92413)
    parser.add_argument("--hash-threshold", type=int, default=20)
    args = parser.parse_args()
    if (
        min(args.train_rows, args.validation_rows) < 1
        or not 1 <= args.hash_threshold <= 1000
    ):
        parser.error(
            "Row limits must be positive and hash threshold must be in 1..1000"
        )
    dataset_dir = args.dataset_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir == dataset_dir or dataset_dir in output_dir.parents:
        parser.error("Choose an output directory outside the source dataset")
    summary = prepare_sample(
        dataset_dir=dataset_dir,
        output_dir=output_dir,
        train_rows=args.train_rows,
        validation_rows=args.validation_rows,
        threshold=args.hash_threshold,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
