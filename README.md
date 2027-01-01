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
pip install "custlytics[polars,causal]" # + campaign effects and uplift (numpy)
pip install "custlytics[polars,wallet]" # + share of wallet (numpy, scipy)
pip install "custlytics[polars,clv,causal,wallet,plot]"   # everything, with charts (matplotlib)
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

## Did the campaign work, and for whom?

Customers who got a campaign are rarely like those who did not, so comparing their spend mostly
measures who was targeted. Hold back a random control group if you can:

```python
from custlytics.causal import UpliftModel, campaign_effect, uplift_by_group, uplift_curve
from custlytics.plotting import plot_uplift_curve

data = cl.generate_campaign(n_customers=10_000, backend="polars")  # one row per customer
covariates = ["recency", "frequency"]  # known before the campaign

campaign_effect(data, "treated", "spend", covariates, randomized=True)
# effect, ci_lower, ci_upper, p_value, control_mean, relative_effect, ...

# Who reacts? Fit on one half of the customers, check on the other.
train, test = data[:5_000], data[5_000:]
model = UpliftModel().fit(train, "treated", "spend", covariates, randomized=True)
scored = model.predict(test)  # adds an uplift column
uplift_by_group(scored, "treated", "spend")  # predicted vs actual effect per group
plot_uplift_curve(uplift_curve(scored, "treated", "spend"))
```

`cl.campaign_data(campaign, tx, ..., campaign_date=...)` builds such a table from your transactions
and a list of treated and held-back customers, without letting the campaign leak into the covariates.

**No control group?** `randomized=False` adjusts for `covariates` with a doubly robust estimator
(double machine learning). The result is only right if the covariates include everything that
influenced both targeting and spending, and no method can verify that from the data. Use
`covariate_balance` to see how different the groups were, and `estimand="att"` to ask only about the
customers who were treated. The default models are linear; any scikit-learn style estimator can
replace them.

How it was checked:

- Estimates agree with DoubleML and EconML, and 95% intervals cover the truth 93-96% of the time in
  simulations.
- LaLonde job training data, where the experiment gives the answer (+$1,794): replacing the control
  group with unrelated survey data gives -$8,498 when comparing means and about +$1,300 when adjusted.
- Hillstrom e-mail test (64,000 customers): for the women's mailing, the top 40% by predicted uplift
  bring 66% of the extra visits. For the men's mailing the ranking hardly beats random. Always check
  the curve before you target.

## Who buys more elsewhere?

Two customers bought ten times each. One bought everything from you, the other does most of their
shopping at a competitor. `WalletModel` estimates the difference from purchase counts plus what you
know about the customers (after
[Glady & Croux, 2009](https://doi.org/10.1177/1094670508328983)):

```python
from custlytics.wallet import WalletModel

customers = cl.generate_wallets(backend="polars")  # transactions, income, tenure, ...

model = WalletModel(average_share=0.4)  # customers make 40% of their purchases with you
model.fit(
    customers,
    "transactions",
    size_covariates=["income"],  # how much do they buy in total?
    share_covariates=["tenure"],  # how loyal are they?
)
model.predict(customers)  # ... | wallet_size | wallet_share | wallet_potential
```

**Use it to rank customers, not to forecast amounts.** Purchases elsewhere are never observed, so the
model rests on assumptions you have to supply:

- **`average_share` is required.** Purchase data barely reveal its level. In a simulation, entering
  half the true value almost tripled the predicted purchases elsewhere, but the top 10% of customers
  stayed 79% the same. Entering too much hurts the ranking more than entering too little. Market
  share is a lower bound. `average_share="estimate"` infers it as in the paper and warns with the
  plausible range.
- **`unexplained`** says what it means if someone buys more than similar customers: a larger wallet
  (`"size"`, the default) or a larger share for you (`"share"`). This can reverse the ranking, and the
  data cannot tell which is right.
- **You need an outside signal of wallet size**, such as income or company size. We hid part of the
  real orders in two public datasets and tried to rank customers by what was hidden. With an outside
  signal the model clearly beat ranking by current purchases on UCI Online Retail (rank correlation
  0.54 vs 0.36) and tied on CDNOW (0.47). With only past purchases there was no reliable gain.

`goodness_of_fit` tests whether the purchase counts match the model. If you can, survey a few hundred
customers and compare.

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
| `campaign_data(...)` | Pre-campaign covariates and post-campaign outcomes per customer |
| `causal.campaign_effect(...)` | Average effect of a campaign with confidence interval |
| `causal.covariate_balance(...)` | How comparable treated and control customers were |
| `causal.UpliftModel` | Expected effect per customer (DR-learner) |
| `causal.uplift_by_group(...)`, `causal.uplift_curve(...)` | Predicted vs actual uplift, gain from targeting |
| `wallet.WalletModel` | Size, share and potential of each customer's wallet |
| `clv.BetaGeoFitter`, `clv.ParetoNBDFitter` | Purchase-count models: BG/NBD and Pareto/NBD |
| `clv.GammaGammaFitter` | Average order value model |
| `clv.predict_clv(...)` | P(alive), expected purchases, expected order value and discounted CLV per customer |
| `diagnostics.evaluate_holdout(...)` | Holdout errors of a model next to a naive baseline |
| `diagnostics.holdout_by_frequency(...)` | Mean actual and predicted holdout purchases by past purchases |
| `plotting.plot_cohort_retention(...)`, `plot_rfm_segments(...)`, `plot_holdout(...)`, `plot_survival(...)`, `plot_uplift_curve(...)` | matplotlib charts, return the Axes |
| `generate_transactions(...)`, `generate_campaign(...)`, `generate_wallets(...)` | Synthetic data for examples and tests |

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
- [x] Share of wallet
- [x] Uplift and causal effect estimation for campaigns

## License

MIT
