import narwhals as nw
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
        counts = out.group_by(c).agg(nw.len()).sort(c)["len"].to_list()
        assert max(counts) - min(counts) <= 1  # quantile bins are balanced
    assert out["segment"].null_count() == 0
    assert set(out["segment"].unique().to_list()) <= set(cl.SEGMENTS.values())
    best = out.filter(nw.col("r_score") == 5, nw.col("f_score") == 5)
    assert set(best["segment"].to_list()) == {"champions"}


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
