from datetime import datetime

import narwhals as nw
import pytest
from conftest import END, rows

import custlytics as cl

# Remission times of the 6-MP group in Freireich et al. (1963), the textbook Kaplan-Meier example.
EVENTS = [6, 6, 6, 7, 10, 13, 16, 22, 23]
CENSORED = [6, 9, 10, 11, 17, 19, 20, 25, 32, 32, 34, 35]


def frame(data, backend: str):  # type: ignore[no-untyped-def]
    return nw.from_dict(data, backend=backend).to_native()


def missing(native, col: str) -> set[object]:  # type: ignore[no-untyped-def]
    f = nw.from_native(native)
    return set(f.filter(nw.col(col).is_null())["customer_id"].to_list())


def test_kaplan_meier_textbook(backend: str) -> None:
    data = {
        "duration": EVENTS + CENSORED,
        "event": [True] * len(EVENTS) + [False] * len(CENSORED),
    }
    native = frame(data, backend)
    out = cl.kaplan_meier(native)
    assert type(out) is type(native)
    got = {r["time"]: r for r in nw.from_native(out).rows(named=True)}
    assert (got[0]["at_risk"], got[0]["survival"], got[0]["ci_lower"]) == (21, 1.0, 1.0)
    assert (got[6]["at_risk"], got[6]["events"], got[6]["censored"]) == (21, 3, 1)
    expected = {6: 0.8571, 7: 0.8067, 10: 0.7529, 13: 0.6902, 16: 0.6275, 22: 0.5378, 23: 0.4482}
    assert {t: got[t]["survival"] for t in expected} == pytest.approx(expected, abs=5e-5)
    assert got[35]["survival"] == got[23]["survival"]
    # Log-log 95% interval, as reported by lifelines.
    assert (got[10]["ci_lower"], got[10]["ci_upper"]) == pytest.approx((0.50320, 0.88936), abs=1e-5)


def test_kaplan_meier_groups_match_separate_fits() -> None:
    data = {"duration": [1, 2, 3, 1, 4], "event": [1, 0, 1, 1, 0], "g": ["a", "a", "a", "b", "b"]}
    f = nw.from_dict(data, backend="polars")
    both = nw.from_native(cl.kaplan_meier(f.to_native(), by="g"))
    for g in ("a", "b"):
        alone = nw.from_native(cl.kaplan_meier(f.filter(nw.col("g") == g).to_native()))
        assert both.filter(nw.col("g") == g).drop("g").rows() == alone.rows()
    last = both.filter(nw.col("g") == "a").rows(named=True)[-1]
    assert (last["survival"], last["ci_lower"], last["ci_upper"]) == (0.0, None, None)


def test_time_to_repeat(tx) -> None:  # type: ignore[no-untyped-def]
    out = cl.time_to_repeat(tx, "customer_id", "date", END)
    assert type(out) is type(tx)
    got = rows(out)
    # A's two orders on the first day count as one purchase.
    assert {k: (r["duration"], r["event"]) for k, r in got.items()} == {
        "A": (10.0, True),
        "B": (10.0, False),
        "C": (16.0, True),
    }
    assert got["A"]["second_purchase"] == datetime(2025, 1, 11)
    assert missing(out, "second_purchase") == {"B"}


def test_churn_labels_by_hand(tx) -> None:  # type: ignore[no-untyped-def]
    # Data ends 2025-03-20. Last purchases: A 03-05, B 01-21, C 01-31, D 03-20.
    out = cl.churn_labels(tx, "customer_id", "date", inactivity_days=40)
    assert type(out) is type(tx)
    got = rows(out)
    assert {k: (r["days_inactive"], r["churned"]) for k, r in got.items()} == {
        "A": (15.0, False),
        "B": (58.0, True),
        "C": (48.0, True),
        "D": (0.0, False),
    }
    assert got["A"]["duration"] == 78 - 40  # censored 40 days before the end
    assert (got["B"]["duration"], got["C"]["duration"]) == (0.0, 16.0)
    assert missing(out, "duration") == {"D"}  # acquired 38 days ago: too recent to judge
    curve = nw.from_native(cl.kaplan_meier(out))
    assert curve["at_risk"].to_list()[0] == 3
    # The boundary itself is not churn.
    edge = rows(cl.churn_labels(tx, "customer_id", "date", inactivity_days=58))
    assert not edge["B"]["churned"]


def test_automatic_threshold(tx) -> None:  # type: ignore[no-untyped-def]
    # Gaps between purchase days: A 10, 20, 33; C 16; D 38.
    got = rows(cl.churn_labels(tx, "customer_id", "date"))
    assert {r["threshold_days"] for r in got.values()} == {38.0}
    got = rows(cl.churn_labels(tx, "customer_id", "date", quantile=0.5))
    assert {r["threshold_days"] for r in got.values()} == {20.0}


def test_errors(tx, backend: str) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError, match="inactivity_days"):
        cl.churn_labels(tx, "customer_id", "date", inactivity_days=0)
    with pytest.raises(ValueError, match="quantile"):
        cl.churn_labels(tx, "customer_id", "date", quantile=1)
    with pytest.raises(ValueError, match="bought twice"):
        once = nw.from_native(tx).filter(nw.col("customer_id") == "B").to_native()
        cl.churn_labels(once, "customer_id", "date")
    with pytest.raises(ValueError, match="confidence"):
        cl.kaplan_meier(frame({"duration": [1.0], "event": [True]}, backend), confidence=95)
    with pytest.raises(ValueError, match=">= 0"):
        cl.kaplan_meier(frame({"duration": [-1.0], "event": [True]}, backend))
    with pytest.raises(ValueError, match="known duration"):
        cl.kaplan_meier(frame({"duration": [float("nan")], "event": [True]}, "pandas"))
