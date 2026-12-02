<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/<kullanıcı-adın>/custlytics/main/assets/logo-dark.svg">
    <img alt="custlytics" src="https://raw.githubusercontent.com/<kullanıcı-adın>/custlytics/main/assets/logo-light.svg" width="480">
  </picture>
</p>

# custlytics

Lightweight customer analytics for **pandas and polars**: RFM segmentation, cohort retention,
customer KPIs and [lifetimes](https://github.com/CamDavidsonPilon/lifetimes)-compatible summaries.

- **One API, both backends.** Pass a pandas or polars DataFrame and you get the same type back
  (built on [narwhals](https://narwhals-dev.github.io/narwhals/)).
- **Light.** The only runtime dependency is narwhals. No SciPy, no PyMC.
- **Probabilistic CLV.** BG/NBD and Gamma-Gamma models with lifetimes-compatible method names,
  validated against lifetimes on the CDNOW dataset. Optional extra: `custlytics[clv]`.

## Install

```bash
pip install "custlytics[polars]"        # or [pandas]
pip install "custlytics[polars,clv]"    # + BG/NBD and Gamma-Gamma (numpy, scipy)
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
from custlytics.clv import BetaGeoFitter, GammaGammaFitter, predict_clv

summary = cl.summary_data_from_transaction_data(tx, "customer_id", "date", "amount", freq="W")
bgf = BetaGeoFitter().fit(summary)  # purchase frequency + dropout
ggf = GammaGammaFitter().fit(summary)  # average order value

scores = predict_clv(summary, bgf, ggf, time=12, freq="W")
# ... | p_alive | expected_purchases | expected_avg_value | clv
```

`predict_clv` returns the same frame type it receives. The fitters also accept arrays and expose
the lifetimes method names (`conditional_probability_alive`,
`conditional_expected_number_of_purchases_up_to_time`, `customer_lifetime_value`, ...), so
porting lifetimes code is mostly an import change. Fitting one million customers takes a few
seconds.

## API

| Function | What it returns |
| --- | --- |
| `rfm(...)` | Recency (days), frequency, monetary per customer; 1-5 quantile scores and segment labels |
| `cohort_retention(...)` | Monthly or weekly acquisition cohorts, long table or retention matrix |
| `customer_metrics(...)` | Orders, total spend (historical CLV), AOV, tenure, average days between purchases |
| `kpis(...)` | Business-level KPIs as a dict |
| `summary_data_from_transaction_data(...)` | lifetimes-style `frequency, recency, T, monetary_value` |
| `clv.BetaGeoFitter`, `clv.GammaGammaFitter` | BG/NBD and Gamma-Gamma models |
| `clv.predict_clv(...)` | P(alive), expected purchases, expected order value and discounted CLV per customer |
| `generate_transactions(...)` | Synthetic transaction log for examples and tests |

### RFM segments

Segments are derived from the R and F scores (1-5): `champions`, `loyal_customers`,
`potential_loyalists`, `new_customers`, `promising`, `need_attention`, `about_to_sleep`,
`at_risk`, `cannot_lose_them`, `hibernating`. The full mapping is exposed as `cl.SEGMENTS`.

## Development

```bash
uv sync --all-extras
uv run pytest          # every test runs on both pandas and polars
uv run ruff check . && uv run mypy src
```

## Roadmap

- [x] Probabilistic CLV: BG/NBD + Gamma-Gamma
- [ ] Pareto/NBD and model diagnostics (calibration/holdout split)
- [ ] Churn labelling and survival curves
- [ ] LazyFrame / DuckDB support
- [ ] Uplift and causal effect estimation for campaigns

## License

MIT
