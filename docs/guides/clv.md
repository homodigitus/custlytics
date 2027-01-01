# Customer lifetime value

Two models work together. A purchase model (BG/NBD or Pareto/NBD) predicts how often a customer will buy
and whether they are still active. The Gamma-Gamma model predicts how much they spend per purchase.

```python
import custlytics as cl
from custlytics.clv import BetaGeoFitter, GammaGammaFitter, predict_clv

tx = cl.generate_transactions(n_customers=2_000, backend="polars")
summary = cl.summary_data_from_transaction_data(
    tx, "customer_id", "date", "amount", freq="W"
)

purchases = BetaGeoFitter().fit(summary)
value = GammaGammaFitter().fit(summary)
scores = predict_clv(summary, purchases, value, time=12, freq="W")
columns = [
    "customer_id",
    "p_alive",
    "expected_purchases",
    "expected_avg_value",
    "clv",
]
print(scores.sort("clv", descending=True).select(columns).head(4))
```

```text
┌─────────────┬─────────┬────────────────────┬────────────────────┬──────────┐
│ customer_id ┆ p_alive ┆ expected_purchases ┆ expected_avg_value ┆ clv      │
╞═════════════╪═════════╪════════════════════╪════════════════════╪══════════╡
│ C01844      ┆ 0.98    ┆ 32.72              ┆ 534.41             ┆ 16532.13 │
│ C01866      ┆ 0.96    ┆ 20.30              ┆ 820.58             ┆ 15776.43 │
│ C01726      ┆ 0.93    ┆ 25.36              ┆ 587.22             ┆ 14117.09 │
│ C00010      ┆ 0.95    ┆ 26.44              ┆ 537.01             ┆ 13478.10 │
└─────────────┴─────────┴────────────────────┴────────────────────┴──────────┘
```

- `p_alive`: probability that the customer is still active
- `expected_purchases`: in the next `time` months
- `expected_avg_value`: expected value per purchase
- `clv`: expected spend in the next `time` months, discounted at 1% per month

!!! note "`freq` must match"

    `freq` is the time unit of the summary, days (`"D"`) or weeks (`"W"`). Reading weekly data as daily
    would inflate CLV several times over, so `predict_clv` asks for it explicitly.

## Does it work on your data?

Fit on an early period and compare predictions with what the same customers did next:

```python
from datetime import datetime

from custlytics.clv import ParetoNBDFitter
from custlytics.diagnostics import evaluate_holdout
from custlytics.plotting import plot_holdout

split = cl.calibration_and_holdout_data(
    tx, "customer_id", "date", datetime(2025, 9, 30), freq="W"
)
models = {
    "BG/NBD": BetaGeoFitter().fit(split),
    "Pareto/NBD": ParetoNBDFitter().fit(split),
}
for name, model in models.items():
    r = evaluate_holdout(split, model)
    print(f"{name}: total error {r['total_error']:+.0%}")
    print(f"  RMSE {r['rmse']:.2f}, naive baseline {r['rmse_naive']:.2f}")
```

```text
BG/NBD: total error -4%
  RMSE 1.71, naive baseline 2.69
Pareto/NBD: total error -1%
  RMSE 1.72, naive baseline 2.69
```

```python
plot_holdout(split, models)
```

![Actual and predicted purchases in the holdout period](../img/fig-holdout.png)

The naive baseline assumes that everybody keeps buying at their past rate. **If a model does not beat it,
do not rely on its CLV.**

## Keep in mind

- The models assume a constant purchase rate. Seasonality breaks that: on UCI Online Retail, neither
  model beat the naive baseline, and both predicted 24% too few purchases, most likely because the
  holdout period covered the pre-Christmas season.
- Gamma-Gamma assumes that order value does not depend on purchase frequency. Check the correlation in
  your data.
- CLV here is revenue. Multiply by your margin to get profit.
- If a fit is unstable, try a small penalty: `BetaGeoFitter(penalizer_coef=0.001)`.
