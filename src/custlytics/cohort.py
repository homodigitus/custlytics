"""Acquisition cohorts and retention."""

from __future__ import annotations

from typing import Any

import narwhals as nw
from narwhals.typing import IntoDataFrameT

from custlytics._utils import to_frame

_PERIODS = ("M", "W")
_US_PER_DAY = 86_400_000_000


def _period_start(col: str, period: str) -> nw.Expr:
    """Truncate a datetime to the start of its calendar month or ISO (Monday) week."""
    if period == "M":
        return nw.col(col).dt.truncate("1mo")
    day = nw.col(col).dt.truncate("1d")
    offset = ((day.dt.weekday().cast(nw.Int64) - 1) * _US_PER_DAY).cast(nw.Duration("us"))
    return day - offset


def cohort_retention(
    transactions: IntoDataFrameT,
    customer_id_col: str,
    datetime_col: str,
    period: str = "M",
    *,
    wide: bool = False,
) -> IntoDataFrameT:
    """Group customers by the period of their first purchase and track activity.

    Parameters
    ----------
    period:
        ``"M"`` (calendar months) or ``"W"`` (ISO weeks, starting Monday).
    wide:
        If False (default) returns a long table with columns
        ``cohort, period_number, n_customers, cohort_size, retention``.
        If True returns a retention matrix: one row per cohort, one column per period number.
    """
    if period not in _PERIODS:
        raise ValueError(f"period must be one of {_PERIODS}, got {period!r}")
    frame = to_frame(transactions, [customer_id_col, datetime_col])

    activity = (
        frame.select(customer_id_col, _period_start(datetime_col, period).alias("_period"))
        .unique()
        .with_columns(nw.col("_period").min().over(customer_id_col).alias("cohort"))
        .with_columns(_period_number(period).alias("period_number"))
    )

    long = (
        activity.group_by("cohort", "period_number")
        .agg(nw.col(customer_id_col).n_unique().alias("n_customers"))
        .with_columns(
            nw.col("n_customers").max().over("cohort").alias("cohort_size"),
        )
        .with_columns((nw.col("n_customers") / nw.col("cohort_size")).alias("retention"))
        .sort("cohort", "period_number")
    )

    if not wide:
        return long.to_native()  # type: ignore[no-any-return]
    return _to_wide(long).to_native()  # type: ignore[no-any-return]


def _period_number(period: str) -> nw.Expr:
    p, c = nw.col("_period"), nw.col("cohort")
    if period == "M":
        return (p.dt.year() - c.dt.year()) * 12 + (p.dt.month() - c.dt.month())
    return ((p - c).dt.total_seconds() // (7 * 86_400)).cast(nw.Int64)


def _to_wide(long: nw.DataFrame[Any]) -> nw.DataFrame[Any]:
    wide = long.pivot(on="period_number", index=["cohort", "cohort_size"], values="retention").sort(
        "cohort"
    )
    # pandas keeps integer column labels after pivot, polars uses strings: normalise to str.
    wide = wide.rename({c: str(c) for c in wide.columns})
    period_cols = sorted((c for c in wide.columns if c not in ("cohort", "cohort_size")), key=int)
    return wide.select("cohort", "cohort_size", *period_cols)
