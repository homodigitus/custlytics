"""Headline customer KPIs and per-customer metrics."""

from __future__ import annotations

from datetime import datetime

import narwhals as nw
from narwhals.typing import IntoDataFrameT

from custlytics._utils import days_between, resolve_end, to_frame


def customer_metrics(
    transactions: IntoDataFrameT,
    customer_id_col: str,
    datetime_col: str,
    monetary_value_col: str,
    observation_period_end: datetime | None = None,
) -> IntoDataFrameT:
    """Per-customer descriptive metrics.

    Columns: ``n_orders, total_spend, avg_order_value, first_purchase, last_purchase,
    tenure_days, avg_days_between_purchases`` (null for single-purchase customers).
    ``total_spend`` is the historical CLV.
    """
    frame = to_frame(transactions, [customer_id_col, datetime_col, monetary_value_col])
    end = resolve_end(frame, datetime_col, observation_period_end)

    out = (
        frame.filter(nw.col(datetime_col) <= nw.lit(end))
        .group_by(customer_id_col)
        .agg(
            nw.len().alias("n_orders"),
            nw.col(monetary_value_col).sum().alias("total_spend"),
            nw.col(datetime_col).min().alias("first_purchase"),
            nw.col(datetime_col).max().alias("last_purchase"),
        )
        .with_columns(
            (nw.col("total_spend") / nw.col("n_orders")).alias("avg_order_value"),
            days_between(nw.col("first_purchase"), nw.lit(end)).alias("tenure_days"),
            nw.when(nw.col("n_orders") > 1)
            .then(
                days_between(nw.col("first_purchase"), nw.col("last_purchase"))
                / (nw.col("n_orders") - 1)
            )
            .alias("avg_days_between_purchases"),
        )
        .sort(customer_id_col)
    )
    return out.to_native()  # type: ignore[no-any-return]


def kpis(
    transactions: IntoDataFrameT,
    customer_id_col: str,
    datetime_col: str,
    monetary_value_col: str,
) -> dict[str, float]:
    """Business-level KPIs as a plain dict.

    ``n_customers, n_orders, revenue, avg_order_value, orders_per_customer,
    revenue_per_customer, repeat_purchase_rate``.
    """
    frame = to_frame(transactions, [customer_id_col, datetime_col, monetary_value_col])
    per_customer = frame.group_by(customer_id_col).agg(nw.len().alias("n"))
    n_customers = per_customer.shape[0]
    n_orders = frame.shape[0]
    revenue = float(frame.select(nw.col(monetary_value_col).sum()).item())
    repeaters = per_customer.filter(nw.col("n") > 1).shape[0]
    return {
        "n_customers": n_customers,
        "n_orders": n_orders,
        "revenue": revenue,
        "avg_order_value": revenue / n_orders if n_orders else 0.0,
        "orders_per_customer": n_orders / n_customers if n_customers else 0.0,
        "revenue_per_customer": revenue / n_customers if n_customers else 0.0,
        "repeat_purchase_rate": repeaters / n_customers if n_customers else 0.0,
    }
