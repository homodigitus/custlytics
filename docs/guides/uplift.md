# Campaign effects and uplift

"Customers who got the e-mail spent more" does not mean that the e-mail worked. Campaigns usually go to
customers who would have bought anyway.

## Did it work?

The reliable way is to hold back a **random control group**. Then the difference is the effect:

```python
import custlytics as cl
from custlytics.causal import campaign_effect

data = cl.generate_campaign(n_customers=10_000, backend="polars")
print(data.drop("true_uplift").head(3))

covariates = ["recency", "frequency"]
effect = campaign_effect(
    data, "treated", "spend", covariates, randomized=True
)
low, high = effect["ci_lower"], effect["ci_upper"]
print(f"effect {effect['effect']:.2f}, 95% interval {low:.2f} to {high:.2f}")
```

```text
┌─────────────┬─────────┬───────────┬─────────┬────────┐
│ customer_id ┆ recency ┆ frequency ┆ treated ┆ spend  │
╞═════════════╪═════════╪═══════════╪═════════╪════════╡
│ C00000      ┆ 115     ┆ 1         ┆ 1       ┆ 76.46  │
│ C00001      ┆ 122     ┆ 7         ┆ 1       ┆ 170.20 │
│ C00002      ┆ 76      ┆ 1         ┆ 1       ┆ 63.25  │
└─────────────┴─────────┴───────────┴─────────┴────────┘
effect 10.11, 95% interval 8.91 to 11.30
```

Covariates are optional here. They only make the interval narrower. Use columns known **before** the
campaign.

### From your own orders

`campaign_data` builds this table from transactions and a list of contacted and held-back customers. It
keeps customers who did not buy and uses only earlier orders as covariates:

```python
from datetime import datetime

import polars as pl

tx = cl.generate_transactions(n_customers=2_000, backend="polars")
start = datetime(2025, 10, 1)
known = (
    tx.filter(pl.col("date") < start)
    .select("customer_id")
    .unique()
    .sort("customer_id")
)
# Use your real assignment here.
campaign = known.with_columns(treated=pl.int_range(pl.len()) % 2)

table = cl.campaign_data(
    campaign, tx, "customer_id", "date", "amount", start, outcome_days=30
)
print(
    table.select(
        "treated", "recency", "frequency", "monetary", "spend_after"
    ).head(3)
)
```

```text
┌─────────┬─────────┬───────────┬──────────┬─────────────┐
│ treated ┆ recency ┆ frequency ┆ monetary ┆ spend_after │
╞═════════╪═════════╪═══════════╪══════════╪═════════════╡
│ 0       ┆ 63.00   ┆ 1         ┆ 241.88   ┆ 0.00        │
│ 1       ┆ 208.00  ┆ 1         ┆ 329.68   ┆ 0.00        │
│ 0       ┆ 243.00  ┆ 1         ┆ 363.89   ┆ 1026.09     │
└─────────┴─────────┴───────────┴──────────┴─────────────┘
```

## No control group?

Set `randomized=False` and list everything that influenced both who was targeted and how much they
spend. The estimate is then adjusted with double machine learning:

```python
targeted = cl.generate_campaign(
    n_customers=10_000, backend="polars", randomized=False
)
spend = (
    targeted.group_by("treated")
    .agg(pl.col("spend").mean())
    .sort("treated")["spend"]
)
adjusted = campaign_effect(
    targeted, "treated", "spend", covariates, randomized=False
)

print(f"comparing averages  {spend[1] - spend[0]:6.2f}")
print(f"adjusted            {adjusted['effect']:6.2f}")
print(f"true effect         {targeted['true_uplift'].mean():6.2f}")
```

```text
comparing averages   31.09
adjusted              9.49
true effect           9.90
```

!!! warning "Nothing can verify this assumption"

    If something important is missing from the covariates, the result is wrong and looks just as
    convincing. `covariate_balance` shows how different the groups were, but only for the columns you
    have. Hold back a random group next time.

Use `estimand="att"` to ask only about customers who were actually treated, which is often the better
question for targeted campaigns.

## Who reacts?

An uplift model predicts the effect for each customer. Fit it on one part of a randomized campaign and
check it on the other:

```python
from custlytics.causal import UpliftModel, uplift_by_group, uplift_curve
from custlytics.plotting import plot_uplift_curve

train, test = data[:5_000], data[5_000:]
model = UpliftModel().fit(
    train, "treated", "spend", covariates, randomized=True
)
scored = model.predict(test)
print(uplift_by_group(scored, "treated", "spend"))
```

```text
┌───────┬───────────┬───────────┬───────────┬────────┬──────────┬──────────┐
│ group ┆ n_treated ┆ n_control ┆ predicted ┆ actual ┆ ci_lower ┆ ci_upper │
╞═══════╪═══════════╪═══════════╪═══════════╪════════╪══════════╪══════════╡
│ 1     ┆ 515       ┆ 486       ┆ 20.01     ┆ 24.60  ┆ 20.68    ┆ 28.53    │
│ 2     ┆ 516       ┆ 485       ┆ 14.74     ┆ 17.37  ┆ 12.92    ┆ 21.83    │
│ 3     ┆ 520       ┆ 480       ┆ 9.99      ┆ 11.29  ┆ 6.82     ┆ 15.76    │
│ 4     ┆ 493       ┆ 507       ┆ 5.54      ┆ 3.55   ┆ -1.38    ┆ 8.48     │
│ 5     ┆ 532       ┆ 466       ┆ -0.51     ┆ 0.03   ┆ -6.89    ┆ 6.96     │
└───────┴───────────┴───────────┴───────────┴────────┴──────────┴──────────┘
```

```python
plot_uplift_curve(uplift_curve(scored, "treated", "spend"))
```

![Gain from treating the customers with the highest uplift first](../img/fig-uplift.png)

If the curve stays close to the dashed line, targeting is no better than picking customers at random.
Otherwise, contact a customer if the predicted uplift times your margin exceeds the cost.

## Keep in mind

- **Targeting does not always pay off.** On the Hillstrom e-mail test (64,000 customers), the top 40% by
  predicted uplift brought 66% of the extra visits for the women's mailing. For the men's mailing, the
  ranking hardly beat random.
- The default models are linear. Any estimator with scikit-learn's `fit` and `predict` can replace them,
  but flexible models need far more data.
- Always include customers who did not buy. Leaving them out biases the effect.
