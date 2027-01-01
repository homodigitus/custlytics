# Getting started

## Install

custlytics needs Python 3.12 or newer. Choose your DataFrame library and the extras you need:

=== "pip"

    ```bash
    pip install "custlytics[polars]"                          # or [pandas]
    pip install "custlytics[polars,clv,causal,wallet,plot]"   # everything
    ```

=== "uv"

    ```bash
    uv add "custlytics[polars]"                               # or [pandas]
    uv add "custlytics[polars,clv,causal,wallet,plot]"        # everything
    ```

| Extra | Adds | Needed for |
| --- | --- | --- |
| `pandas`, `polars` | the DataFrame library | choose at least one |
| `clv` | numpy, SciPy | [lifetime value](guides/clv.md) and model diagnostics |
| `causal` | numpy | [campaign effects and uplift](guides/uplift.md) |
| `wallet` | numpy, SciPy | [share of wallet](guides/wallet.md) |
| `plot` | matplotlib | charts |

## Your data

Most functions take a transaction log with one row per order: a customer id, a date and an amount.
Column names are up to you. Dates must be real datetimes, not text:

=== "polars"

    ```{.python .no-run}
    import polars as pl

    tx = pl.read_csv("orders.csv", try_parse_dates=True).with_columns(pl.col("date").cast(pl.Datetime))
    ```

=== "pandas"

    ```{.python .no-run}
    import pandas as pd

    tx = pd.read_csv("orders.csv", parse_dates=["date"])
    ```

Remove cancelled orders and returns first, or net them against the original order.

No data at hand? Generate some:

```python
import custlytics as cl

tx = cl.generate_transactions(n_customers=1_000, backend="polars")
print(tx.head(3))
```

```text
┌─────────────┬────────────────────────────┬─────────┐
│ customer_id ┆ date                       ┆ amount  │
╞═════════════╪════════════════════════════╪═════════╡
│ C00011      ┆ 2025-01-01 03:12:01.542864 ┆ 354.69  │
│ C00557      ┆ 2025-01-01 04:31:14.223276 ┆ 1132.83 │
│ C00982      ┆ 2025-01-01 12:05:32.630736 ┆ 169.42  │
└─────────────┴────────────────────────────┴─────────┘
```

## First results

```python
for name, value in cl.kpis(tx, "customer_id", "date", "amount").items():
    print(f"{name:22} {value:,.2f}")
```

```text
n_customers            1,000.00
n_orders               3,789.00
revenue                1,528,496.36
avg_order_value        403.40
orders_per_customer    3.79
revenue_per_customer   1,528.50
repeat_purchase_rate   0.67
```

Segment the customers and see who is in which group:

```python
from custlytics.plotting import plot_rfm_segments

segments = cl.rfm(tx, "customer_id", "date", "amount")
plot_rfm_segments(segments)
```

![Customers by RFM segment](img/fig-start-segments.png)

Every function returns a plain DataFrame, so you can filter, join and export as usual:

```python
at_risk = segments.filter(segments["segment"] == "at_risk").sort(
    "monetary", descending=True
)
print(
    at_risk.select("customer_id", "recency", "frequency", "monetary").head(3)
)
```

```text
┌─────────────┬─────────┬───────────┬──────────┐
│ customer_id ┆ recency ┆ frequency ┆ monetary │
╞═════════════╪═════════╪═══════════╪══════════╡
│ C00417      ┆ 147.35  ┆ 5         ┆ 3407.84  │
│ C00988      ┆ 205.93  ┆ 3         ┆ 3407.67  │
│ C00881      ┆ 245.18  ┆ 5         ┆ 3141.75  │
└─────────────┴─────────┴───────────┴──────────┘
```

Next, pick the [guide](index.md#what-do-you-want-to-know) that matches your question.
