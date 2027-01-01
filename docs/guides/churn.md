# Churn and repeat purchases

In a shop nobody cancels. Customers simply stop buying, so churn is a definition rather than an event
you can observe. A second purchase, in contrast, is observed. Start there.

## How many new customers come back?

```python
import custlytics as cl
from custlytics.plotting import plot_survival

tx = cl.generate_transactions(n_customers=2_000, backend="polars")
repeat = cl.time_to_repeat(tx, "customer_id", "date")
curve = cl.kaplan_meier(repeat)
plot_survival(
    curve, cumulative=True, max_time=180, title="Customers who came back"
)
```

![Share of customers who came back over time](../img/fig-repeat.png)

The Kaplan-Meier estimator handles customers who joined recently and have not had time to return. Simply
dividing returning customers by all customers would count them as lost.

Read a single number from the curve:

```python
within_60 = curve.filter(curve["time"] <= 60)["survival"][-1]
print(f"{1 - within_60:.0%} came back within 60 days")
```

```text
55% came back within 60 days
```

## Compare groups

Add any column to the data and pass it as `by`:

```python
import polars as pl

repeat = repeat.with_columns(
    half=pl.when(pl.col("first_purchase").dt.month() <= 6)
    .then(pl.lit("H1"))
    .otherwise(pl.lit("H2"))
)
plot_survival(
    cl.kaplan_meier(repeat, by="half"), cumulative=True, max_time=180
)
```

![Share who came back, by half-year of first purchase](../img/fig-repeat-groups.png)

## Who has gone quiet?

`churn_labels` marks customers whose last purchase is more than `inactivity_days` ago. If you do not set
it, the threshold is the 90th percentile of past gaps between purchases:

```python
churn = cl.churn_labels(tx, "customer_id", "date")
days, share = churn["threshold_days"][0], churn["churned"].mean()
print(f"threshold: {days:.0f} days, churned: {share:.0%}")
```

```text
threshold: 61 days, churned: 64%
```

!!! warning "The automatic threshold is a starting point"

    We labelled customers at an earlier date and checked who came back later. On the one-year UCI Online
    Retail data, 42% of the customers labelled as churned bought again within about three months. On
    CDNOW it was 12% within six months. Gaps longer than your data cannot be observed, so the threshold
    tends to be too short. If you know your buying cycle, set `inactivity_days`.

Check it on your own data by labelling at an earlier date:

```python
from datetime import datetime

past = datetime(2025, 9, 30)
quiet = cl.churn_labels(
    tx, "customer_id", "date", observation_period_end=past
).filter(pl.col("churned"))
later = tx.filter(pl.col("date") > datetime(2025, 10, 1))[
    "customer_id"
].unique()
came_back = quiet["customer_id"].is_in(later.to_list()).mean()
print(f"{came_back:.0%} of them came back")
```

```text
16% of them came back
```

## A target for machine learning

Split by time first, so the label cannot leak into the features:

```python
split = cl.calibration_and_holdout_data(
    tx, "customer_id", "date", datetime(2025, 9, 30), "amount"
)
features = split.select(
    "frequency_cal", "recency_cal", "T_cal", "monetary_value_cal"
)
target = split["frequency_holdout"] == 0
```

For survival regression, pass `duration` and `event` to
[lifelines](https://lifelines.readthedocs.io/) after dropping rows without a duration.
