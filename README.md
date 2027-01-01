<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/homodigitus/custlytics/main/assets/logo-dark.svg">
    <img alt="custlytics" src="https://raw.githubusercontent.com/homodigitus/custlytics/main/assets/logo-light.svg" width="480">
  </picture>
</p>

# custlytics

Lightweight customer analytics for **pandas and polars**: RFM segmentation, cohort retention,
customer KPIs and [lifetimes](https://github.com/CamDavidsonPilon/lifetimes)-compatible summaries.

- **One API, both backends.** Pass a pandas or polars DataFrame and you get the same type back
  (built on [narwhals](https://narwhals-dev.github.io/narwhals/)).
- **Light.** The only required dependency is narwhals. SciPy and matplotlib are optional extras.
- **Probabilistic CLV.** BG/NBD, Pareto/NBD and Gamma-Gamma models with lifetimes-compatible method names,
  validated against lifetimes on the CDNOW dataset. Optional extra: `custlytics[clv]`.

## Install

```bash
pip install "custlytics[polars]"        # or [pandas]
pip install "custlytics[polars,clv]"    # + CLV models (numpy, scipy)
pip install "custlytics[polars,clv,plot]"   # + charts (matplotlib)
```

Requires Python 3.12+.

## Quickstart

```python
import custlytics as cl

tx = cl.generate_transactions(n_customers=1_000, backend="polars")  # customer_id, date, amount

cl.kpis(tx, "customer_id", "date", "amount")
# {'n_customers': 1000, 'n_orders': 3789, 'avg_order_value': 403.4, 'repeat_purchase_rate': 0.667, ...}

rfm = cl.rfm(tx, "customer_id", "date", "amount")
# customer_id | recency | frequency | monetary | r_score | f_score | m_score | rfm_score | segment

retention = cl.cohort_retention(tx, "customer_id", "date", period="M", wide=True)
# cohort | cohort_size | 0 | 1 | 2 | ...

summary = cl.summary_data_from_transaction_data(tx, "customer_id", "date", "amount")
# customer_id | frequency | recency | T | monetary_value
```

## Probabilistic CLV

```python
from custlytics.clv import BetaGeoFitter, GammaGammaFitter, ParetoNBDFitter, predict_clv

summary = cl.summary_data_from_transaction_data(tx, "customer_id", "date", "amount", freq="W")
bgf = BetaGeoFitter().fit(summary)  # purchase frequency + dropout (or ParetoNBDFitter)
ggf = GammaGammaFitter().fit(summary)  # average order value

scores = predict_clv(summary, bgf, ggf, time=12, freq="W")
# ... | p_alive | expected_purchases | expected_avg_value | clv
```

`freq` is required in `predict_clv` and must match the summary: reading weekly data as daily would
inflate CLV several times over. `predict_clv` returns the same frame type it receives. The fitters also accept arrays and expose
the lifetimes method names (`conditional_probability_alive`,
`conditional_expected_number_of_purchases_up_to_time`, `customer_lifetime_value`, ...), so
porting lifetimes code is mostly an import change (plus an explicit `freq` in
`customer_lifetime_value`).

## Does the model work on your data?

Fit on an early period, then compare predictions with what the same customers did next:

```python
from datetime import datetime

from custlytics.diagnostics import evaluate_holdout, holdout_by_frequency
from custlytics.plotting import plot_holdout

split = cl.calibration_and_holdout_data(
    tx, "customer_id", "date", calibration_period_end=datetime(2025, 9, 30), freq="W"
)
bgf = BetaGeoFitter().fit(split)
pnbd = ParetoNBDFitter().fit(split)

evaluate_holdout(split, bgf)  # total_error, mae, rmse, and the same for a naive baseline
holdout_by_frequency(split, bgf)  # mean actual vs predicted by past purchases
plot_holdout(split, {"BG/NBD": bgf, "Pareto/NBD": pnbd})
```

If a model does not beat `mae_naive` / `rmse_naive`, do not rely on its CLV. Seasonality is a common
cause: these models assume a constant purchase rate.

## Churn and repeat purchases

Without a contract nobody cancels, so churn is a definition: no purchase for `inactivity_days`. A
second purchase, in contrast, is actually observed. Both feed the same Kaplan-Meier estimator, which
handles customers whose story is not over yet.

```python
from custlytics.plotting import plot_survival

# What share of new customers comes back, and how fast?
repeat = cl.time_to_repeat(tx, "customer_id", "date")
curve = cl.kaplan_meier(
    repeat
)  # time | at_risk | events | censored | survival | ci_lower | ci_upper
plot_survival(curve, cumulative=True, max_time=180)

# Who has gone quiet? The threshold is derived from past purchase gaps unless you set it.
churn = cl.churn_labels(tx, "customer_id", "date")  # or inactivity_days=90
plot_survival(cl.kaplan_meier(churn))
```

Use `by="segment"` (any column you add) to get one curve per group.

Treat the automatic threshold as a starting point and check `threshold_days`. Backtested on the
one-year UCI Online Retail data, 42% of the customers it labelled as churned bought again within the
next three months; on CDNOW 12% did within six months. To check your own data, label at an earlier
`observation_period_end` and count who came back.

For a machine learning target, avoid leakage by splitting first: `calibration_and_holdout_data` gives
features from the past (`*_cal`), and `frequency_holdout == 0` means no purchase in the holdout.
Survival regression is out of scope; `duration` and `event` can go straight into
[lifelines](https://github.com/CamDavidsonPilon/lifelines) after dropping missing durations.

## Charts

```python
from custlytics.plotting import plot_cohort_retention, plot_rfm_segments

plot_cohort_retention(cl.cohort_retention(tx, "customer_id", "date"))
plot_rfm_segments(rfm)
```

<img alt="Cohort retention heatmap" src="https://raw.githubusercontent.com/homodigitus/custlytics/main/assets/cohort-retention.png" width="720">

## API

| Function | What it returns |
| --- | --- |
| `rfm(...)` | Recency (days), frequency, monetary per customer; 1-5 quantile scores and segment labels |
| `cohort_retention(...)` | Monthly or weekly acquisition cohorts, long table or retention matrix |
| `customer_metrics(...)` | Orders, total spend (historical CLV), AOV, tenure, average days between purchases |
| `kpis(...)` | Business-level KPIs as a dict |
| `summary_data_from_transaction_data(...)` | lifetimes-style `frequency, recency, T, monetary_value` |
| `calibration_and_holdout_data(...)` | Calibration/holdout split, one row per customer |
| `time_to_repeat(...)` | Days from first to second purchase, censored if there is none yet |
| `churn_labels(...)` | Inactivity-based churn label, threshold used, and survival input |
| `kaplan_meier(...)` | Survival curve with confidence intervals, optionally per group |
| `clv.BetaGeoFitter`, `clv.ParetoNBDFitter` | Purchase-count models: BG/NBD and Pareto/NBD |
| `clv.GammaGammaFitter` | Average order value model |
| `clv.predict_clv(...)` | P(alive), expected purchases, expected order value and discounted CLV per customer |
| `diagnostics.evaluate_holdout(...)` | Holdout errors of a model next to a naive baseline |
| `diagnostics.holdout_by_frequency(...)` | Mean actual and predicted holdout purchases by past purchases |
| `plotting.plot_cohort_retention(...)`, `plot_rfm_segments(...)`, `plot_holdout(...)`, `plot_survival(...)` | matplotlib charts, return the Axes |
| `generate_transactions(...)` | Synthetic transaction log for examples and tests |

### RFM segments

Segments are derived from the R and F scores (1-5): `champions`, `loyal_customers`,
`potential_loyalists`, `new_customers`, `promising`, `need_attention`, `about_to_sleep`,
`at_risk`, `cannot_lose_them`, `hibernating`. The full mapping is exposed as `cl.SEGMENTS`.

A score reflects the share of customers with a strictly worse value, so customers with equal values
always get the same score. With many ties (typically one-time buyers), score groups differ in size.

## Development

```bash
uv sync --all-extras
uv run pytest          # every test runs on both pandas and polars
uv run ruff check . && uv run mypy src
```

## Roadmap

- [x] Probabilistic CLV: BG/NBD + Gamma-Gamma
- [x] Pareto/NBD and model diagnostics (calibration/holdout split)
- [x] Charts: cohort heatmap, RFM segments, holdout
- [x] Churn labelling and survival curves
- [ ] LazyFrame / DuckDB support
- [ ] Uplift and causal effect estimation for campaigns

## License

MIT
