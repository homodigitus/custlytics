"""Run with: uv run python examples/quickstart.py"""

import custlytics as cl

tx = cl.generate_transactions(n_customers=1_000, backend="polars")  # or "pandas"

print(cl.kpis(tx, "customer_id", "date", "amount"))

rfm = cl.rfm(tx, "customer_id", "date", "amount")
print(rfm.group_by("segment").len().sort("len", descending=True))

print(cl.cohort_retention(tx, "customer_id", "date", wide=True))

summary = cl.summary_data_from_transaction_data(tx, "customer_id", "date", "amount")
print(summary.head())
