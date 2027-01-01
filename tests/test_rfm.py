from datetime import datetime, timedelta

import narwhals as nw
import polars as pl
import pytest
from conftest import END, rows

import custlytics as cl


def test_raw_values(tx) -> None:  # type: ignore[no-untyped-def]
    out = rows(cl.rfm(tx, "customer_id", "date", "amount", END, scores=False, segments=False))
    assert (out["A"]["recency"], out["A"]["frequency"], out["A"]["monetary"]) == (0.0, 4, 65.0)
    assert (out["B"]["recency"], out["B"]["frequency"], out["B"]["monetary"]) == (10.0, 1, 50.0)
    assert (out["C"]["recency"], out["C"]["frequency"], out["C"]["monetary"]) == (0.0, 2, 160.0)
    assert "r_score" not in out["A"]


def test_scores_and_segments() -> None:
    tx = cl.generate_transactions(n_customers=300, backend="polars")
    out = nw.from_native(cl.rfm(tx, "customer_id", "date", "amount"))
    for c in ("r_score", "f_score", "m_score"):
        assert out[c].min() == 1 and out[c].max() == 5
    assert out["segment"].null_count() == 0
    assert set(out["segment"].unique().to_list()) <= set(cl.SEGMENTS.values())
    best = out.filter(nw.col("r_score") == 5, nw.col("f_score") == 5)
    assert set(best["segment"].to_list()) == {"champions"}


def test_balanced_scores_without_ties() -> None:
    n = 50
    data = {
        "customer_id": list(range(n)),
        "date": [datetime(2025, 1, 1) + timedelta(days=i) for i in range(n)],
        "amount": [float(i) for i in range(n)],
    }
    out = nw.from_native(cl.rfm(pl.DataFrame(data), "customer_id", "date", "amount"))
    assert out["r_score"].to_list() == out["m_score"].to_list() == [i // 10 + 1 for i in range(n)]


def test_equal_values_get_equal_scores(backend: str) -> None:
    """Scores depend on the values only, never on the customer id or row order."""
    tx = nw.from_native(cl.generate_transactions(n_customers=400, backend=backend))
    tx = tx.with_columns(nw.col("date").dt.truncate("1mo"), (nw.col("amount") / 100).round(0))
    out = nw.from_native(cl.rfm(tx.to_native(), "customer_id", "date", "amount"))
    for value, score in (("recency", "r_score"), ("frequency", "f_score"), ("monetary", "m_score")):
        assert out.group_by(value).agg(nw.col(score).n_unique())[score].max() == 1
    assert set(out.filter(nw.col("frequency") == 1)["f_score"].to_list()) == {1}


def test_float_noise_does_not_split_ties(backend: str) -> None:
    amounts = {"A": [0.1, 0.2, 0.3], "B": [0.3, 0.2, 0.1]}  # sums differ in the last bit
    data = {
        "customer_id": [c for c in amounts for _ in range(3)],
        "date": [datetime(2025, 1, d) for _ in amounts for d in (1, 2, 3)],
        "amount": [a for v in amounts.values() for a in v],
    }
    out = rows(
        cl.rfm(nw.from_dict(data, backend=backend).to_native(), "customer_id", "date", "amount")
    )
    assert out["A"]["rfm_score"] == out["B"]["rfm_score"]


def test_backends_agree() -> None:
    pd_out = cl.rfm(cl.generate_transactions(backend="pandas"), "customer_id", "date", "amount")
    pl_out = cl.rfm(cl.generate_transactions(backend="polars"), "customer_id", "date", "amount")
    from polars import from_pandas
    from polars.testing import assert_frame_equal

    assert_frame_equal(from_pandas(pd_out), pl_out, check_dtypes=False)


def test_segments_need_q5(tx) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError, match="q=5"):
        cl.rfm(tx, "customer_id", "date", "amount", q=4)
    out = rows(cl.rfm(tx, "customer_id", "date", "amount", q=3, segments=False))
    assert {r["r_score"] for r in out.values()} <= {1, 2, 3}
