"""Synthetic transaction data for examples and tests."""

from __future__ import annotations

import random
from datetime import datetime, timedelta
from typing import Any, Literal

import narwhals as nw


def generate_transactions(
    n_customers: int = 500,
    start: datetime = datetime(2025, 1, 1),
    days: int = 365,
    seed: int = 42,
    backend: Literal["pandas", "polars"] = "pandas",
) -> Any:
    """Simulate a transaction log with heterogeneous purchase rates and churn.

    Each customer joins at a random date, buys at a customer-specific Poisson rate,
    and may churn after each purchase. Returns columns
    ``customer_id, date, amount`` as a pandas or polars DataFrame.
    """
    rng = random.Random(seed)
    ids: list[str] = []
    dates: list[datetime] = []
    amounts: list[float] = []

    for i in range(n_customers):
        cid = f"C{i:05d}"
        t = rng.uniform(0, days * 0.9)
        rate = rng.gammavariate(0.8, 1 / 20)  # purchases per day
        churn_p = rng.betavariate(1, 4)
        spend = rng.gammavariate(4, 100)  # customer-level average basket
        while t < days:
            ids.append(cid)
            dates.append(start + timedelta(days=t))
            amounts.append(round(rng.gammavariate(6, spend / 6), 2))
            if rng.random() < churn_p:
                break
            t += rng.expovariate(rate) if rate > 0 else days

    data = {"customer_id": ids, "date": dates, "amount": amounts}
    return nw.from_dict(data, backend=backend).sort("date").to_native()
