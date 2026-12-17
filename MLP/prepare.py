"""Prepare every eligible flow for the full MLP baseline."""

import argparse
from pathlib import Path

from processing.prepare import FullDataPreparation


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
