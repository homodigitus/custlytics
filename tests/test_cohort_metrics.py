from datetime import datetime

import narwhals as nw
import pytest
from conftest import END, rows

import custlytics as cl


def test_cohort_long(tx) -> None:  # type: ignore[no-untyped-def]
    out = nw.from_native(cl.cohort_retention(tx, "customer_id", "date"))
    got = [
        (r["cohort"].month, r["period_number"], r["n_customers"], r["retention"])
        for r in out.rows(named=True)
    ]
    # Jan cohort {A,B,C}: A returns in March. Feb cohort {D}: returns in March.
    assert got == [(1, 0, 3, 1.0), (1, 2, 1, pytest.approx(1 / 3)), (2, 0, 1, 1.0), (2, 1, 1, 1.0)]


def test_cohort_wide(tx) -> None:  # type: ignore[no-untyped-def]
    out = nw.from_native(cl.cohort_retention(tx, "customer_id", "date", wide=True))
    assert out.columns == ["cohort", "cohort_size", "0", "1", "2"]
    assert out["cohort_size"].to_list() == [3, 1]


def test_cohort_weekly(tx) -> None:  # type: ignore[no-untyped-def]
    out = nw.from_native(cl.cohort_retention(tx, "customer_id", "date", period="W"))
    # 2025-01-01 is a Wednesday -> A's cohort week starts Monday 2024-12-30.
    assert out["cohort"].min() == datetime(2024, 12, 30)
    assert all(d.weekday() == 0 for d in out["cohort"].to_list())
    first = out.filter(nw.col("period_number") == 0)["retention"].to_list()
    assert first == [1.0] * len(first)
    with pytest.raises(ValueError, match="period"):
        cl.cohort_retention(tx, "customer_id", "date", period="Q")


def test_customer_metrics(tx) -> None:  # type: ignore[no-untyped-def]
    out = rows(cl.customer_metrics(tx, "customer_id", "date", "amount", END))
    a = out["A"]
    assert (a["n_orders"], a["total_spend"], a["avg_order_value"]) == (4, 65.0, 16.25)
    assert a["avg_days_between_purchases"] == pytest.approx(
        (datetime(2025, 1, 31) - datetime(2025, 1, 1, 9)).total_seconds() / 86_400 / 3
    )
    frame = nw.from_native(cl.customer_metrics(tx, "customer_id", "date", "amount", END))
    nulls = frame.filter(nw.col("avg_days_between_purchases").is_null())["customer_id"]
    assert nulls.to_list() == ["B"]  # single-purchase customer


def test_kpis(tx) -> None:  # type: ignore[no-untyped-def]
    k = cl.kpis(tx, "customer_id", "date", "amount")
    assert k["n_customers"] == 4 and k["n_orders"] == 10
    assert k["revenue"] == 380.0
    assert k["repeat_purchase_rate"] == 0.75  # B is the only one-time buyer
