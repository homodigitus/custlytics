"""custlytics: lightweight customer analytics for pandas and polars."""

from custlytics.campaign import campaign_data
from custlytics.cohort import cohort_retention
from custlytics.datasets import generate_campaign, generate_transactions, generate_wallets
from custlytics.metrics import customer_metrics, kpis
from custlytics.rfm import SEGMENTS, rfm
from custlytics.summary import (
    calibration_and_holdout_data,
    summary_data_from_transaction_data,
)
from custlytics.survival import churn_labels, kaplan_meier, time_to_repeat

__all__ = [
    "SEGMENTS",
    "calibration_and_holdout_data",
    "campaign_data",
    "churn_labels",
    "cohort_retention",
    "customer_metrics",
    "generate_campaign",
    "generate_transactions",
    "generate_wallets",
    "kaplan_meier",
    "kpis",
    "rfm",
    "summary_data_from_transaction_data",
    "time_to_repeat",
]
__version__ = "0.6.0"
