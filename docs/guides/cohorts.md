# Retention by cohort

A cohort is everyone who first bought in the same month. Following cohorts shows whether customers come
back, without new customers hiding the picture.

```python
import custlytics as cl

tx = cl.generate_transactions(n_customers=2_000, backend="polars")
cohorts = cl.cohort_retention(tx, "customer_id", "date")
print(cohorts.head(4))
```

```text
┌─────────────────────┬───────────────┬─────────────┬─────────────┬───────────┐
│ cohort              ┆ period_number ┆ n_customers ┆ cohort_size ┆ retention │
╞═════════════════════╪═══════════════╪═════════════╪═════════════╪═══════════╡
│ 2025-01-01 00:00:00 ┆ 0             ┆ 200         ┆ 200         ┆ 1.00      │
│ 2025-01-01 00:00:00 ┆ 1             ┆ 66          ┆ 200         ┆ 0.33      │
│ 2025-01-01 00:00:00 ┆ 2             ┆ 55          ┆ 200         ┆ 0.28      │
│ 2025-01-01 00:00:00 ┆ 3             ┆ 51          ┆ 200         ┆ 0.26      │
└─────────────────────┴───────────────┴─────────────┴─────────────┴───────────┘
```

`retention` is the share of the cohort that bought again in that period. Use `period="W"` for weeks
(starting Monday) and `wide=True` for a matrix with one column per period.

```python
from custlytics.plotting import plot_cohort_retention

plot_cohort_retention(cohorts)
```

![Cohort retention heatmap](../img/fig-cohorts.png)

**How to read it:** go down a column to compare cohorts at the same age, and along a row to follow one
cohort. Blank cells lie in the future.

## Keep in mind

- The last period is usually incomplete, so its values are too low.
- Retention here means "bought in this period", not "still a customer". Someone who buys every three
  months is missing in most columns. For the time until customers return, see
  [churn and repeat purchases](churn.md).
- Small cohorts jump around. Check the size (`n`) next to each label.
