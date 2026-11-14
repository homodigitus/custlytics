from datetime import datetime

import pytest
from conftest import END, rows

import custlytics as cl


def test_returns_same_type(tx) -> None:  # type: ignore[no-untyped-def]
    out = cl.summary_data_from_transaction_data(tx, "customer_id", "date")
    assert type(out) is type(tx)


def test_lifetimes_semantics(tx) -> None:  # type: ignore[no-untyped-def]
    out = rows(
        cl.summary_data_from_transaction_data(
            tx, "customer_id", "date", "amount", observation_period_end=END
        )
    )
    assert set(out) == {"A", "B", "C"}  # D only buys after END
    assert (out["A"]["frequency"], out["A"]["recency"], out["A"]["T"]) == (2, 30.0, 30.0)
    assert out["A"]["monetary_value"] == 25.0  # mean of repeat purchases (20, 30)
    assert (out["B"]["frequency"], out["B"]["recency"], out["B"]["T"]) == (0, 0.0, 10.0)
    assert out["B"]["monetary_value"] == 0.0
    assert (out["C"]["frequency"], out["C"]["recency"], out["C"]["T"]) == (1, 16.0, 16.0)
    assert out["C"]["monetary_value"] == 60.0


def test_weekly_unit(tx) -> None:  # type: ignore[no-untyped-def]
    out = rows(
        cl.summary_data_from_transaction_data(
            tx, "customer_id", "date", observation_period_end=END, freq="W"
        )
    )
    assert out["A"]["T"] == pytest.approx(30 / 7)
    assert "monetary_value" not in out["A"]


def test_default_end_is_last_transaction(tx) -> None:  # type: ignore[no-untyped-def]
    out = rows(cl.summary_data_from_transaction_data(tx, "customer_id", "date"))
    assert out["D"]["T"] == (datetime(2025, 3, 20) - datetime(2025, 2, 10)).days


def test_errors(tx) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(KeyError, match="nope"):
        cl.summary_data_from_transaction_data(tx, "nope", "date")
    with pytest.raises(ValueError, match="freq"):
        cl.summary_data_from_transaction_data(tx, "customer_id", "date", freq="Y")


def test_intraday_end_matches_lifetimes(tx) -> None:  # type: ignore[no-untyped-def]
    # Filter on the raw end timestamp, but measure T from the start of that day.
    end = datetime(2025, 1, 31, 23, 59)
    out = rows(cl.summary_data_from_transaction_data(tx, "customer_id", "date", "amount", end))
    assert out["A"]["T"] == 30.0
    assert out["A"]["frequency"] == 2  # the 2025-01-31 purchase is kept
