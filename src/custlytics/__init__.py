"""custlytics: lightweight customer analytics for pandas and polars."""

from custlytics.cohort import cohort_retention
from custlytics.datasets import generate_transactions
from custlytics.metrics import customer_metrics, kpis
from custlytics.rfm import SEGMENTS, rfm
from custlytics.summary import summary_data_from_transaction_data

__all__ = [
    "SEGMENTS",
    "cohort_retention",
    "customer_metrics",
    "generate_transactions",
    "kpis",
    "rfm",
    "summary_data_from_transaction_data",
]
__version__ = "0.1.0"
