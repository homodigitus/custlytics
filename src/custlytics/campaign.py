"""Turn a transaction log and a campaign list into data for effect estimation."""

from __future__ import annotations

import warnings
from datetime import datetime, timedelta

import narwhals as nw
from narwhals.typing import IntoDataFrameT

from custlytics._utils import days_between, start_of_day, to_frame


def campaign_data(
    campaign: IntoDataFrameT,
    transactions: IntoDataFrameT,
    customer_id_col: str,
    datetime_col: str,
    monetary_value_col: str,
    campaign_date: datetime,
    outcome_days: int = 30,
) -> IntoDataFrameT:
    """Add pre-campaign behaviour and post-campaign outcomes to a list of customers.

    Covariates only use days before ``campaign_date`` and outcomes only days from it on, so the
    campaign cannot leak into the covariates.

    Parameters
    ----------
    campaign:
        One row per customer who was contacted or deliberately held back, with the customer id
        and any other columns (at least a treatment column). All columns are kept. Include the
        customers who did not buy: leaving them out biases the effect.
    transactions:
        Transaction log in the same DataFrame library.
    campaign_date:
        Day the campaign started. Purchases on that day count as outcomes.
    outcome_days:
        Length of the outcome window in days.

    Returns
    -------
    DataFrame
        ``campaign`` plus

        * covariates: ``recency`` (days since last purchase), ``tenure`` (days since first
          purchase), ``frequency`` (orders) and ``monetary`` (total spend). Customers without an
          earlier purchase have 0 orders and spend, and a missing recency and tenure.
        * outcomes: ``orders_after``, ``spend_after`` and ``purchased_after`` (0/1).
    """
    if outcome_days < 1:
        raise ValueError("outcome_days must be >= 1")
    customers = to_frame(campaign, [customer_id_col])
    frame = to_frame(transactions, [customer_id_col, datetime_col, monetary_value_col])
    if customers[customer_id_col].n_unique() != len(customers):
        raise ValueError("campaign must have one row per customer")

    start = start_of_day(campaign_date)
    end = start + timedelta(days=outcome_days)
    last = frame.select(nw.col(datetime_col).max()).item()
    if last < end - timedelta(days=1):
        warnings.warn(
            f"Transactions end on {last:%Y-%m-%d}, before the last outcome day "
            f"({end - timedelta(days=1):%Y-%m-%d}): outcomes may be incomplete",
            stacklevel=2,
        )

    day = nw.col(datetime_col).dt.truncate("1d")
    before = (
        frame.filter(nw.col(datetime_col) < nw.lit(start))
        .with_columns(day.alias("_day"))
        .group_by(customer_id_col)
        .agg(
            nw.col("_day").max().alias("_last"),
            nw.col("_day").min().alias("_first"),
            nw.len().alias("frequency"),
            nw.col(monetary_value_col).sum().alias("monetary"),
        )
        .with_columns(
            days_between(nw.col("_last"), nw.lit(start)).alias("recency"),
            days_between(nw.col("_first"), nw.lit(start)).alias("tenure"),
        )
        .select(customer_id_col, "recency", "tenure", "frequency", "monetary")
    )
    after = (
        frame.filter(nw.col(datetime_col) >= nw.lit(start), nw.col(datetime_col) < nw.lit(end))
        .group_by(customer_id_col)
        .agg(
            nw.len().alias("orders_after"),
            nw.col(monetary_value_col).sum().alias("spend_after"),
        )
    )
    out = (
        customers.join(before, on=customer_id_col, how="left")
        .join(after, on=customer_id_col, how="left")
        .with_columns(
            nw.col("frequency", "orders_after").fill_null(0).cast(nw.Int64),
            nw.col("monetary", "spend_after").fill_null(0).cast(nw.Float64),
        )
        .with_columns((nw.col("orders_after") > 0).cast(nw.Int64).alias("purchased_after"))
        .sort(customer_id_col)
    )
    return out.to_native()  # type: ignore[no-any-return]
