"""Out-of-sample checks for the purchase-count models (needs ``custlytics[clv]``).

Typical flow::

    split = cl.calibration_and_holdout_data(tx, "customer_id", "date", datetime(2025, 9, 30))
    model = ParetoNBDFitter().fit(split)  # uses the *_cal columns
    evaluate_holdout(split, model)
"""

from __future__ import annotations

from typing import Any

import narwhals as nw
import numpy as np
from narwhals.typing import IntoDataFrameT

from custlytics._utils import same_backend, to_frame
from custlytics.clv import Array, TransactionModel, _columns

_SPLIT_COLS = ["frequency_cal", "recency_cal", "T_cal", "frequency_holdout", "duration_holdout"]


def _actual_and_predicted(split: Any, model: TransactionModel) -> tuple[Array, Array]:
    to_frame(split, _SPLIT_COLS)
    x, t_x, T, actual, duration = _columns(split, *_SPLIT_COLS)
    return actual, model.predict(duration, x, t_x, T)


def evaluate_holdout(split: Any, model: TransactionModel) -> dict[str, float]:
    """Compare predicted with actual holdout purchases.

    ``split`` is the output of :func:`custlytics.calibration_and_holdout_data` and ``model``
    must be fitted on its calibration columns.

    Returns ``n_customers``, ``actual_purchases``, ``predicted_purchases``, ``total_error``
    (relative error of the total, 0.1 = 10% too high), and the per-customer ``mae`` and
    ``rmse``. ``mae_naive`` and ``rmse_naive`` score a baseline that assumes every customer
    keeps buying at their calibration rate; a useful model should beat it.
    """
    actual, predicted = _actual_and_predicted(split, model)
    x, T, duration = _columns(split, "frequency_cal", "T_cal", "duration_holdout")
    naive = np.divide(x, T, out=np.zeros_like(x), where=T > 0) * duration
    total = float(actual.sum())

    def mae(pred: Array) -> float:
        return float(np.mean(np.abs(pred - actual)))

    def rmse(pred: Array) -> float:
        return float(np.sqrt(np.mean((pred - actual) ** 2)))

    return {
        "n_customers": len(actual),
        "actual_purchases": total,
        "predicted_purchases": float(predicted.sum()),
        "total_error": float(predicted.sum()) / total - 1 if total else float("nan"),
        "mae": mae(predicted),
        "rmse": rmse(predicted),
        "mae_naive": mae(naive),
        "rmse_naive": rmse(naive),
    }


def holdout_by_frequency(
    split: IntoDataFrameT, model: TransactionModel, max_frequency: int = 7
) -> IntoDataFrameT:
    """Mean actual and predicted holdout purchases by calibration frequency.

    Customers with ``frequency_cal >= max_frequency`` share the last row. Columns:
    ``frequency_cal, n_customers, actual, predicted``.
    """
    if max_frequency < 1:
        raise ValueError("max_frequency must be >= 1")
    frame = to_frame(split, _SPLIT_COLS)
    actual, predicted = _actual_and_predicted(split, model)
    (x,) = _columns(split, "frequency_cal")
    bucket = np.minimum(x, max_frequency).astype(int)
    data = {"frequency_cal": bucket.tolist(), "a": actual.tolist(), "p": predicted.tolist()}
    return (  # type: ignore[no-any-return]
        same_backend(frame, data)
        .group_by("frequency_cal")
        .agg(
            nw.len().alias("n_customers"),
            nw.col("a").mean().alias("actual"),
            nw.col("p").mean().alias("predicted"),
        )
        .sort("frequency_cal")
        .to_native()
    )
