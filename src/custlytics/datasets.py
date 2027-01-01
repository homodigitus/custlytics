"""Synthetic transaction data for examples and tests."""

from __future__ import annotations

import math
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


def generate_campaign(
    n_customers: int = 5_000,
    seed: int = 42,
    backend: Literal["pandas", "polars"] = "pandas",
    *,
    randomized: bool = True,
) -> Any:
    """Simulate a campaign with a known effect per customer.

    The campaign works best on customers who have been away for a while and does nothing for
    frequent buyers, who would have bought anyway. With ``randomized=False`` it is aimed at recent
    and frequent buyers, so simply comparing treated with untreated customers is misleading.

    Returns columns ``customer_id, recency, frequency, treated, spend, true_uplift``.
    """
    rng = random.Random(seed)
    data: dict[str, list[Any]] = {
        name: []
        for name in ("customer_id", "recency", "frequency", "treated", "spend", "true_uplift")
    }
    for i in range(n_customers):
        recency = round(rng.uniform(0, 180))
        frequency = 1 + int(rng.expovariate(1 / 3))
        uplift = max(0.0, 5 + 0.15 * recency - 3 * frequency)
        p = 0.5
        if not randomized:
            p = 1 / (1 + math.exp(0.012 * (recency - 90) - 0.25 * (frequency - 3.5)))
        treated = int(rng.random() < p)
        spend = 60 + 12 * frequency - 0.2 * recency + uplift * treated + rng.gauss(0, 30)
        row = (f"C{i:05d}", recency, frequency, treated, round(spend, 2), uplift)
        for name, value in zip(data, row, strict=True):
            data[name].append(value)
    return nw.from_dict(data, backend=backend).to_native()


def generate_wallets(
    n_customers: int = 5_000,
    seed: int = 42,
    backend: Literal["pandas", "polars"] = "pandas",
) -> Any:
    """Simulate customers whose purchases elsewhere are known, to test wallet models.

    Income drives how much customers buy in total and tenure how much of it they buy from you.
    Customers also differ in ways the covariates do not show.

    Returns columns ``customer_id, income, tenure, transactions, true_size, true_share``.
    """
    rng = random.Random(seed)
    data: dict[str, list[Any]] = {
        name: []
        for name in ("customer_id", "income", "tenure", "transactions", "true_size", "true_share")
    }
    for i in range(n_customers):
        income = round(rng.gauss(50, 15), 1)
        tenure = round(rng.uniform(0, 10), 1)
        rate = 15 * math.exp(0.03 * (income - 50)) * rng.gammavariate(3, 1 / 3)
        share = 1 / (1 + math.exp(1.5 - 0.25 * tenure))
        size, clock = 0, rng.expovariate(1)
        while clock < rate:  # Poisson count: arrivals at unit rate
            size += 1
            clock += rng.expovariate(1)
        bought = sum(rng.random() < share for _ in range(size))
        row = (f"C{i:05d}", income, tenure, bought, size, share)
        for name, value in zip(data, row, strict=True):
            data[name].append(value)
    return nw.from_dict(data, backend=backend).to_native()
