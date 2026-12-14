"""Pair two model reports by seed and summarize candidate minus reference MAE."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

import yaml


def index(rows, seeds):
    by_seed = {row["seed"]: row for row in rows}
    if len(by_seed) != len(rows) or set(by_seed) != set(seeds):
        raise ValueError("Provide exactly one result per requested seed")
    for row in rows:
        for key in ("mae", "rmse"):
            if not math.isfinite(row[key]) or row[key] < 0:
                raise ValueError(f"Invalid {key}")
    return by_seed


def compare(candidate, reference, seeds):
    if len(set(seeds)) != len(seeds) or len(seeds) < 2:
        raise ValueError("At least two distinct seeds are required")
    left, right = index(candidate, seeds), index(reference, seeds)
    signature = set()
    for row in candidate + reference:
        pair_id = row.get("pair_id")
        if not pair_id:
            raise ValueError("Missing pair_id. Score the checkpoint again on the shared prepared split.")
        signature.add((row["split"], row["rows"], row["preprocessor_hash"], pair_id))
    if len(signature) != 1:
        raise ValueError("Results use different prepared files, splits, row counts or preprocessing states")
    differences = [left[s]["mae"] - right[s]["mae"] for s in seeds]
    return {
        "split": left[seeds[0]]["split"],
        "pair_id": left[seeds[0]]["pair_id"],
        "rows": left[seeds[0]]["rows"],
        "candidate_minus_reference_mae": dict(zip(seeds, differences)),
        "mean_difference": mean(differences),
        "sample_sd": stdev(differences),
        "mean_metrics": {
            name: {
                metric: mean(row[metric] for row in rows) for metric in ("mae", "rmse")
            }
            for name, rows in (("candidate", candidate), ("reference", reference))
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--seeds", choices=["pilot", "final"], required=True)
    parser.add_argument(
        "--comparison", type=Path, default=Path("configs/ae_comparison.yaml")
    )
    args = parser.parse_args()
    seeds = yaml.safe_load(args.comparison.read_text())[args.seeds]
    print(
        json.dumps(
            compare(
                json.loads(args.candidate.read_text()),
                json.loads(args.reference.read_text()),
                seeds,
            ),
            indent=2,
        )
    )
