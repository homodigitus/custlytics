"""Classic RFM analysis: raw values, quantile scores and named segments."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import narwhals as nw
from narwhals.typing import IntoDataFrameT

from custlytics._utils import days_between, resolve_end, same_backend, to_frame

# (R, F) score patterns on a 1-5 scale -> segment. Later rules override earlier ones.
_SEGMENT_RULES: list[tuple[range, range, str]] = [
    (range(1, 3), range(1, 3), "hibernating"),
    (range(1, 3), range(3, 5), "at_risk"),
    (range(1, 3), range(5, 6), "cannot_lose_them"),
    (range(3, 4), range(1, 3), "about_to_sleep"),
    (range(3, 4), range(3, 4), "need_attention"),
    (range(3, 5), range(4, 6), "loyal_customers"),
    (range(4, 5), range(1, 2), "promising"),
    (range(5, 6), range(1, 2), "new_customers"),
    (range(4, 6), range(2, 4), "potential_loyalists"),
    (range(5, 6), range(4, 6), "champions"),
]

SEGMENTS: dict[tuple[int, int], str] = {
    (r, f): name for rs, fs, name in _SEGMENT_RULES for r in rs for f in fs
}
"""Lookup of (r_score, f_score) -> segment name for 5-level scores."""


def rfm(
    transactions: IntoDataFrameT,
    customer_id_col: str,
    datetime_col: str,
    monetary_value_col: str,
    observation_period_end: datetime | None = None,
    *,
    scores: bool = True,
    segments: bool = True,
    q: int = 5,
) -> IntoDataFrameT:
    """Compute RFM metrics per customer.

    * ``recency``   days since the last purchase (lower is better)
    * ``frequency`` number of transactions
    * ``monetary``  total spend

    With ``scores=True`` adds ``r_score``, ``f_score``, ``m_score`` (1..q, higher is better)
    and a concatenated ``rfm_score`` string. With ``segments=True`` (requires ``q=5``) adds
    a ``segment`` label based on the R and F scores.

    A score is ``1 + floor(q * share of customers with a strictly worse value)``. Customers
    with equal values therefore always get equal scores, and score groups can differ in size:
    if 60% of customers bought once, all of them get ``f_score`` 1 and the next group gets 4.
    """
    frame = to_frame(transactions, [customer_id_col, datetime_col, monetary_value_col])
    end = resolve_end(frame, datetime_col, observation_period_end)

    out = (
        frame.filter(nw.col(datetime_col) <= nw.lit(end))
        .group_by(customer_id_col)
        .agg(
            nw.col(datetime_col).max().alias("_last"),
            nw.len().alias("frequency"),
            nw.col(monetary_value_col).sum().alias("monetary"),
        )
        .with_columns(days_between(nw.col("_last"), nw.lit(end)).alias("recency"))
        .select(customer_id_col, "recency", "frequency", "monetary")
    )

    if scores or segments:
        out = _add_scores(out, q)
    if segments:
        if q != 5:
            raise ValueError("segments=True requires q=5")
        out = _add_segments(out)
    return out.sort(customer_id_col).to_native()  # type: ignore[no-any-return]


def _quantile_score(expr: nw.Expr, n: int, q: int) -> nw.Expr:
    """Score 1..q from the share of customers with a strictly lower value.

    The rank depends on the value alone, so equal values always get equal scores. Rounding
    absorbs float noise, e.g. the same spend summed in a different order.
    """
    strictly_lower = expr.round(8).rank(method="min").cast(nw.Int64) - 1
    return (strictly_lower * q // n + 1).cast(nw.Int8)


def _add_scores(frame: nw.DataFrame[Any], q: int) -> nw.DataFrame[Any]:
    if q < 2:
        raise ValueError("q must be >= 2")
    n = frame.shape[0]
    frame = frame.with_columns(
        # Recency: more recent (smaller) is better, so rank the negated value.
        _quantile_score(-nw.col("recency"), n, q).alias("r_score"),
        _quantile_score(nw.col("frequency").cast(nw.Float64), n, q).alias("f_score"),
        _quantile_score(nw.col("monetary").cast(nw.Float64), n, q).alias("m_score"),
    )
    return frame.with_columns(
        nw.concat_str([nw.col(c).cast(nw.String) for c in ("r_score", "f_score", "m_score")]).alias(
            "rfm_score"
        )
    )


def _add_segments(frame: nw.DataFrame[Any]) -> nw.DataFrame[Any]:
    keys = list(SEGMENTS)
    lookup = same_backend(
        frame,
        {
            "r_score": [r for r, _ in keys],
            "f_score": [f for _, f in keys],
            "segment": list(SEGMENTS.values()),
        },
    ).with_columns(nw.col("r_score", "f_score").cast(nw.Int8))
    return frame.join(lookup, on=["r_score", "f_score"], how="left")
