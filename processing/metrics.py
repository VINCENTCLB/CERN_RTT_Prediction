"""Accumulate RTT errors across batches in the original target units."""

import math

import numpy as np


class RegressionErrors:
    def __init__(self):
        self.rows = 0
        self.absolute = 0.0
        self.squared = 0.0

    def add(self, predictions, targets):
        predictions = np.asarray(predictions, dtype=np.float64)
        targets = np.asarray(targets, dtype=np.float64)
        if predictions.ndim != 1 or predictions.shape != targets.shape:
            raise ValueError("Predictions and targets must be matching one-dimensional arrays.")
        errors = predictions - targets
        self.absolute += float(np.abs(errors).sum())
        self.squared += float(np.square(errors).sum())
        self.rows += errors.size

    def compute(self, split):
        if self.rows == 0:
            raise ValueError(f"Cannot score {split} without labeled rows.")
        if not math.isfinite(self.squared):
            raise ValueError(f"Non-finite RTT errors in {split}.")
        return {
            "mae": self.absolute / self.rows,
            "rmse": math.sqrt(self.squared / self.rows),
        }
