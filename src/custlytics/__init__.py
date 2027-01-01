"""custlytics: lightweight customer analytics for pandas and polars."""

from custlytics.cohort import cohort_retention
from custlytics.datasets import generate_transactions
from custlytics.metrics import customer_metrics, kpis
from custlytics.rfm import SEGMENTS, rfm
from custlytics.summary import (
    calibration_and_holdout_data,
    summary_data_from_transaction_data,
)

__all__ = [
    "SEGMENTS",
    "calibration_and_holdout_data",
    "cohort_retention",
    "customer_metrics",
    "generate_transactions",
    "kpis",
    "rfm",
    "summary_data_from_transaction_data",
]
__version__ = "0.3.0"
