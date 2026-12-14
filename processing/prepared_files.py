"""Identify the split and feature/target pair in prepared Parquet files."""

from uuid import uuid4


def new_pair_metadata(split):
    """Give both files from one preparation and split the same identifier."""
    return {b"pair_id": uuid4().hex.encode(), b"split": split.encode()}


def check_split(split, metadata):
    """Require the stored split for feature-only and labeled inputs."""
    if (metadata.metadata or {}).get(b"split") != split.encode():
        raise ValueError(f"Expected a prepared {split} file. Check the input or regenerate its cache.")


def check_labeled_pair(split, features, targets):
    """Validate two Parquet file footers before reading any rows."""
    feature_tags = features.metadata or {}
    target_tags = targets.metadata or {}
    pair_id = feature_tags.get(b"pair_id")
    if not pair_id or pair_id != target_tags.get(b"pair_id"):
        raise ValueError(
            f"{split} features and targets have different or missing pair IDs. Prepare them again."
        )
    check_split(split, features)
    check_split(split, targets)
    if features.num_rows != targets.num_rows:
        raise ValueError("Feature and target row counts differ")
    if features.num_row_groups != targets.num_row_groups:
        raise ValueError("Feature and target row groups differ")
    return pair_id.decode("ascii")
