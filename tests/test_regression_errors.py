import math

import numpy as np
import pytest

from processing.metrics import RegressionErrors


def test_errors_weight_batches_by_row_count():
    errors = RegressionErrors()
    errors.add(np.array([0.0, 3.0]), np.array([1.0, 1.0]))
    errors.add(np.array([8.0]), np.array([3.0]))

    assert errors.rows == 3
    assert errors.compute("validation") == pytest.approx(
        {"mae": 8 / 3, "rmse": math.sqrt(30 / 3)}
    )


def test_errors_reject_empty_evaluation():
    with pytest.raises(ValueError, match="Cannot score test without labeled rows"):
        RegressionErrors().compute("test")


@pytest.mark.parametrize(
    ("predictions", "targets"),
    [([[1.0], [3.0]], [1.0, 3.0]), ([1.0], [1.0, 3.0])],
)
def test_errors_reject_shapes_that_would_broadcast(predictions, targets):
    errors = RegressionErrors()
    with pytest.raises(ValueError, match="matching one-dimensional arrays"):
        errors.add(predictions, targets)
    assert errors.rows == 0


@pytest.mark.parametrize("prediction", [np.nan, np.inf])
def test_errors_reject_nonfinite_predictions(prediction):
    errors = RegressionErrors()
    errors.add(np.array([prediction]), np.array([1.0]))

    with pytest.raises(ValueError, match="Non-finite RTT errors in validation"):
        errors.compute("validation")
