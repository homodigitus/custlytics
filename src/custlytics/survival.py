"""Churn labels, time to repeat purchase and Kaplan-Meier survival curves.

``churn_labels`` and ``time_to_repeat`` return one row per customer with a ``duration`` (days)
and an ``event`` column. Pass either to :func:`kaplan_meier`, or to a survival library such as
lifelines for regression models.
"""

from __future__ import annotations

from datetime import datetime
from math import exp, isfinite, log, sqrt
from statistics import NormalDist
from typing import Any

import narwhals as nw
from narwhals.typing import IntoDataFrameT

from custlytics._utils import days_between, resolve_end, same_backend, start_of_day, to_frame


def _purchase_days(
    transactions: Any, customer_id_col: str, datetime_col: str, end: datetime | None
) -> tuple[nw.DataFrame[Any], datetime]:
    """One row per customer and purchase day, up to and including the last observed day."""
    frame = to_frame(transactions, [customer_id_col, datetime_col])
    end_day = start_of_day(resolve_end(frame, datetime_col, end))
    days = (
        frame.select(customer_id_col, nw.col(datetime_col).dt.truncate("1d").alias("_day"))
        .filter(nw.col("_day") <= nw.lit(end_day))
        .unique()
    )
    return days, end_day


def _gaps(days: nw.DataFrame[Any], customer_id_col: str) -> nw.DataFrame[Any]:
    """Days since the customer's previous purchase day, in date order; first purchases dropped."""
    return (
        days.sort(customer_id_col, "_day")
        .with_columns(nw.col("_day").shift(1).over(customer_id_col).alias("_previous"))
        .filter(~nw.col("_previous").is_null())
        .with_columns(days_between(nw.col("_previous"), nw.col("_day")).alias("_gap"))
    )


def churn_labels(
    transactions: IntoDataFrameT,
    customer_id_col: str,
    datetime_col: str,
    inactivity_days: float | None = None,
    observation_period_end: datetime | None = None,
    *,
    quantile: float = 0.9,
) -> IntoDataFrameT:
    """Label customers as churned after a period without purchases.

    Without a contract, churn is a definition rather than an observed event: a customer counts as
    churned when the last purchase is more than ``inactivity_days`` ago.

    Parameters
    ----------
    inactivity_days:
        Days of silence after which a customer counts as churned. If omitted, it is the
        ``quantile`` of all observed gaps between purchase days: with the default 0.9, 90% of
        past gaps were at most this long. Treat it as a starting point: frequent buyers
        contribute more gaps, and gaps longer than the data cannot be observed, so it tends
        to be too short. Set it yourself if you know the buying cycle.
    observation_period_end:
        Last day (inclusive) of the data. Defaults to the day of the latest transaction.

    Returns
    -------
    DataFrame
        Same type as the input, one row per customer:

        * ``first_purchase``, ``last_purchase``, ``days_inactive``
        * ``threshold_days``: the threshold that was used
        * ``churned``: ``days_inactive > threshold_days``
        * ``duration``, ``event``: input for :func:`kaplan_meier`. ``duration`` runs from the
          first to the last purchase for churned customers. The others are known to be active
          until ``threshold_days`` before the end, so they are censored there. Customers acquired
          after that point are too recent to judge and get a missing ``duration``.
    """
    if inactivity_days is not None and not inactivity_days > 0:
        raise ValueError("inactivity_days must be > 0")
    if not 0 < quantile < 1:
        raise ValueError("quantile must be between 0 and 1")
    days, end_day = _purchase_days(
        transactions, customer_id_col, datetime_col, observation_period_end
    )
    if inactivity_days is None:
        gaps = _gaps(days, customer_id_col)["_gap"]
        if gaps.is_empty():
            raise ValueError("No customer bought twice: pass inactivity_days explicitly")
        inactivity_days = gaps.quantile(quantile, interpolation="higher")
    threshold = float(inactivity_days)

    tenure = days_between(nw.col("first_purchase"), nw.lit(end_day))
    lifetime = days_between(nw.col("first_purchase"), nw.col("last_purchase"))
    out = (
        days.group_by(customer_id_col)
        .agg(
            nw.col("_day").min().alias("first_purchase"),
            nw.col("_day").max().alias("last_purchase"),
        )
        .with_columns(
            days_between(nw.col("last_purchase"), nw.lit(end_day)).alias("days_inactive"),
            nw.lit(threshold).alias("threshold_days"),
        )
        .with_columns((nw.col("days_inactive") > threshold).alias("churned"))
        .with_columns(
            nw.when(nw.col("churned"))
            .then(lifetime)
            .otherwise(nw.when(tenure > threshold).then(tenure - threshold))
            .alias("duration"),
            nw.col("churned").alias("event"),
        )
        .sort(customer_id_col)
    )
    return out.to_native()  # type: ignore[no-any-return]


def time_to_repeat(
    transactions: IntoDataFrameT,
    customer_id_col: str,
    datetime_col: str,
    observation_period_end: datetime | None = None,
) -> IntoDataFrameT:
    """Days from the first to the second purchase day, one row per customer.

    Unlike churn, a second purchase is an observed event, so this needs no threshold. Customers
    who have not come back yet are censored on the last observed day. ``1 - survival`` from
    :func:`kaplan_meier` is then the share of customers who came back within a given time.

    Returns ``first_purchase``, ``second_purchase`` (missing if there is none), ``duration`` and
    ``event`` in the same DataFrame type as the input. Same-day orders count as one purchase.
    """
    days, end_day = _purchase_days(
        transactions, customer_id_col, datetime_col, observation_period_end
    )
    second = (
        _gaps(days, customer_id_col)
        .group_by(customer_id_col)
        .agg(nw.col("_day").min().alias("second_purchase"))
    )
    first = days.group_by(customer_id_col).agg(nw.col("_day").min().alias("first_purchase"))
    returned = ~nw.col("second_purchase").is_null()
    out = (
        first.join(second, on=customer_id_col, how="left")
        .with_columns(
            nw.when(returned)
            .then(days_between(nw.col("first_purchase"), nw.col("second_purchase")))
            .otherwise(days_between(nw.col("first_purchase"), nw.lit(end_day)))
            .alias("duration"),
            returned.alias("event"),
        )
        .sort(customer_id_col)
    )
    return out.to_native()  # type: ignore[no-any-return]


def kaplan_meier(
    data: IntoDataFrameT,
    by: str | None = None,
    *,
    duration_col: str = "duration",
    event_col: str = "event",
    confidence: float = 0.95,
) -> IntoDataFrameT:
    """Kaplan-Meier estimate of the share of customers without the event over time.

    Parameters
    ----------
    data:
        One row per customer, e.g. from :func:`churn_labels` or :func:`time_to_repeat`. Rows with
        a missing duration are ignored.
    by:
        Optional column to estimate one curve per group (segment, channel, ...).
    event_col:
        True/1 if the event happened at ``duration``, False/0 if the customer is censored.
    confidence:
        Level of the pointwise log-log confidence intervals (Greenwood variance).

    Returns
    -------
    DataFrame
        Same type as the input, with (``by``,) ``time``, ``at_risk``, ``events``, ``censored``,
        ``survival``, ``ci_lower`` and ``ci_upper``. Each curve starts at time 0 and has one row
        per distinct duration. The interval is missing once survival reaches 0.
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    columns = [duration_col, event_col, *([by] if by else [])]
    frame = to_frame(data, columns).select(columns).drop_nulls()
    if frame.is_empty():
        raise ValueError("No rows with a known duration")
    if frame[duration_col].min() < 0:
        raise ValueError("Durations must be >= 0")

    counts = (
        frame.with_columns(nw.col(event_col).cast(nw.Int64))
        .group_by([*([by] if by else []), duration_col])
        .agg(nw.len().alias("_n"), nw.col(event_col).sum().alias("_events"))
        .sort([*([by] if by else []), duration_col])
    )
    groups: dict[Any, list[tuple[float, int, int]]] = {}
    for row in counts.rows(named=True):
        key = row[by] if by else None
        groups.setdefault(key, []).append(
            (float(row[duration_col]), int(row["_n"]), int(row["_events"]))
        )

    names = ["time", "at_risk", "events", "censored", "survival", "ci_lower", "ci_upper"]
    out: dict[str, list[Any]] = {name: [] for name in ([by] if by else []) + names}
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    for key, steps in groups.items():
        for values in _curve(steps, z):
            if by:
                out[by].append(key)
            for name, value in zip(names, values, strict=True):
                out[name].append(value)
    return same_backend(frame, out).to_native()  # type: ignore[no-any-return]


def _curve(steps: list[tuple[float, int, int]], z: float) -> list[tuple[Any, ...]]:
    if steps[0][0] > 0:
        steps = [(0.0, 0, 0), *steps]
    at_risk = sum(n for _, n, _ in steps)
    survival, variance = 1.0, 0.0
    rows: list[tuple[Any, ...]] = []
    for time, n, events in steps:
        survival *= 1 - events / at_risk
        left = at_risk - events
        variance += events / (at_risk * left) if left else float("inf")
        lower: float | None = survival
        upper: float | None = survival
        if survival == 0 or not isfinite(variance):
            lower = upper = None
        elif survival < 1:
            width = z * sqrt(variance) / abs(log(survival))
            lower, upper = survival ** exp(width), survival ** exp(-width)
        rows.append((time, at_risk, events, n - events, survival, lower, upper))
        at_risk -= n
    return rows
