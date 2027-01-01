"""lifetimes-style RFM summary (frequency, recency, T, monetary_value).

The output follows the conventions of ``lifetimes.utils.summary_data_from_transaction_data``
so it can feed BG/NBD, Pareto/NBD and Gamma-Gamma models directly:

* ``frequency``      number of *repeat* purchase periods (distinct periods - 1)
* ``recency``        time between the first and the last purchase
* ``T``              time between the first purchase and the end of the observation period
* ``monetary_value`` mean value of repeat purchases (0 for customers without repeats)
"""

from __future__ import annotations

from datetime import datetime, timedelta

import narwhals as nw
from narwhals.typing import IntoDataFrameT

from custlytics._utils import days_between, freq_to_days, resolve_end, to_frame


def summary_data_from_transaction_data(
    transactions: IntoDataFrameT,
    customer_id_col: str,
    datetime_col: str,
    monetary_value_col: str | None = None,
    observation_period_end: datetime | None = None,
    freq: str = "D",
) -> IntoDataFrameT:
    """Aggregate a transaction log into one row per customer.

    Parameters
    ----------
    transactions:
        pandas or polars DataFrame with one row per transaction.
    customer_id_col, datetime_col:
        Column names for the customer identifier and the transaction timestamp.
    monetary_value_col:
        Optional transaction value column. Adds ``monetary_value`` to the output.
    observation_period_end:
        End of the observation window. Defaults to the latest transaction.
        Transactions after this date are dropped.
    freq:
        Time unit of ``recency`` and ``T``: ``"D"`` (days) or ``"W"`` (weeks).

    Returns
    -------
    A DataFrame of the same type as the input.
    """
    cols = [customer_id_col, datetime_col]
    if monetary_value_col:
        cols.append(monetary_value_col)
    frame = to_frame(transactions, cols)
    unit = freq_to_days(freq)
    end = resolve_end(frame, datetime_col, observation_period_end)
    # Like lifetimes: filter on the raw end, but measure T from the day it falls on.
    end_day = end
    if isinstance(end, datetime):
        end_day = end.replace(hour=0, minute=0, second=0, microsecond=0)

    # Collapse to one row per customer per day: same-day orders count as one purchase.
    aggs = [] if not monetary_value_col else [nw.col(monetary_value_col).sum().alias("_value")]
    daily = (
        frame.filter(nw.col(datetime_col) <= nw.lit(end))
        .with_columns(nw.col(datetime_col).dt.truncate("1d").alias("_day"))
        .group_by(customer_id_col, "_day")
        .agg(nw.len().alias("_n"), *aggs)
    )

    summary = (
        daily.group_by(customer_id_col)
        .agg(
            nw.len().alias("_periods"),
            nw.col("_day").min().alias("_first"),
            nw.col("_day").max().alias("_last"),
        )
        .with_columns(
            (nw.col("_periods") - 1).alias("frequency"),
            (days_between(nw.col("_first"), nw.col("_last")) / unit).alias("recency"),
            (days_between(nw.col("_first"), nw.lit(end_day)) / unit).alias("T"),
        )
    )

    if monetary_value_col:
        # Mean value of repeat purchases only (the first purchase is excluded).
        repeat_value = (
            daily.join(summary.select(customer_id_col, "_first"), on=customer_id_col)
            .filter(nw.col("_day") > nw.col("_first"))
            .group_by(customer_id_col)
            .agg(nw.col("_value").mean().alias("monetary_value"))
        )
        summary = summary.join(repeat_value, on=customer_id_col, how="left").with_columns(
            nw.col("monetary_value").fill_null(0.0)
        )

    out = summary.drop("_periods", "_first", "_last").sort(customer_id_col)
    return out.to_native()  # type: ignore[no-any-return]


def calibration_and_holdout_data(
    transactions: IntoDataFrameT,
    customer_id_col: str,
    datetime_col: str,
    calibration_period_end: datetime,
    monetary_value_col: str | None = None,
    observation_period_end: datetime | None = None,
    freq: str = "D",
) -> IntoDataFrameT:
    """Split a transaction log into a calibration and a holdout period, one row per customer.

    Fit a model on the calibration columns, then check its predictions against what the same
    customers did in the holdout period. Customers first seen in the holdout are left out.

    Parameters
    ----------
    calibration_period_end, observation_period_end:
        Last day (inclusive) of the calibration and of the holdout period. The latter defaults
        to the day of the latest transaction.
    freq:
        Time unit of ``recency_cal``, ``T_cal`` and ``duration_holdout``: ``"D"`` or ``"W"``.

    Returns
    -------
    A DataFrame of the same type as the input with ``frequency_cal``, ``recency_cal``,
    ``T_cal``, ``frequency_holdout`` (days with a purchase) and ``duration_holdout``. With
    ``monetary_value_col`` also ``monetary_value_cal`` and ``monetary_value_holdout`` (mean
    value per purchase day, 0 without purchases).
    """
    cols = [customer_id_col, datetime_col, *([monetary_value_col] if monetary_value_col else [])]
    frame = to_frame(transactions, cols)
    unit = freq_to_days(freq)
    cal_day = _start_of_day(calibration_period_end)
    end_day = _start_of_day(resolve_end(frame, datetime_col, observation_period_end))
    if end_day <= cal_day:
        raise ValueError("calibration_period_end must be before the end of the observation period")

    metrics = ["frequency", "recency", "T", *(["monetary_value"] if monetary_value_col else [])]
    cal_end = cal_day + timedelta(days=1, microseconds=-1)
    if frame.filter(nw.col(datetime_col) <= nw.lit(cal_end)).is_empty():
        raise ValueError("No transactions in the calibration period")
    summary = summary_data_from_transaction_data(
        transactions, customer_id_col, datetime_col, monetary_value_col, cal_end, freq
    )
    calibration = nw.from_native(summary, eager_only=True).rename({c: f"{c}_cal" for c in metrics})

    day = nw.col(datetime_col).dt.truncate("1d").alias("_day")
    value = [nw.col(monetary_value_col).sum().alias("_value")] if monetary_value_col else []
    mean_value = [nw.col("_value").mean().alias("monetary_value_holdout")] if value else []
    holdout = (
        frame.with_columns(day)
        .filter(nw.col("_day") > nw.lit(cal_day), nw.col("_day") <= nw.lit(end_day))
        .group_by(customer_id_col, "_day")
        .agg(nw.len().alias("_n"), *value)
        .group_by(customer_id_col)
        .agg(nw.len().alias("frequency_holdout"), *mean_value)
    )
    out = calibration.join(holdout, on=customer_id_col, how="left").with_columns(
        nw.col("frequency_holdout").fill_null(0).cast(nw.Int64),
        nw.lit((end_day - cal_day).days / unit).alias("duration_holdout"),
    )
    if monetary_value_col:
        out = out.with_columns(nw.col("monetary_value_holdout").fill_null(0.0))
    return out.sort(customer_id_col).to_native()


def _start_of_day(moment: datetime) -> datetime:
    return moment.replace(hour=0, minute=0, second=0, microsecond=0)
