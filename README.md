<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/homodigitus/custlytics/main/assets/logo-dark.svg">
    <img alt="custlytics" src="https://raw.githubusercontent.com/homodigitus/custlytics/main/assets/logo-light.svg" width="480">
  </picture>
</p>

<p align="center">
  <a href="https://pypi.org/project/custlytics/"><img alt="PyPI" src="https://img.shields.io/pypi/v/custlytics?color=0f766e"></a>
  <a href="https://pypi.org/project/custlytics/"><img alt="Python versions" src="https://img.shields.io/pypi/pyversions/custlytics?color=0f766e"></a>
  <a href="https://github.com/homodigitus/custlytics/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/homodigitus/custlytics/actions/workflows/ci.yml/badge.svg?branch=main"></a>
</p>

<p align="center"><b><a href="https://homodigitus.github.io/custlytics/">Documentation</a></b></p>

# custlytics

Customer analytics for **pandas and polars**. Turn a list of orders into answers about your customers.

| Question | Guide |
| --- | --- |
| Who are my best customers, and who is slipping away? | [RFM segments](https://homodigitus.github.io/custlytics/guides/rfm/) |
| Do newer customers stay longer than older ones? | [Cohort retention](https://homodigitus.github.io/custlytics/guides/cohorts/) |
| How many new customers come back, and how fast? | [Churn and repeat purchases](https://homodigitus.github.io/custlytics/guides/churn/) |
| What will a customer be worth next year? | [Lifetime value](https://homodigitus.github.io/custlytics/guides/clv/) |
| Did the campaign work, and for whom? | [Campaign effects and uplift](https://homodigitus.github.io/custlytics/guides/uplift/) |
| Who buys more from competitors? | [Share of wallet](https://homodigitus.github.io/custlytics/guides/wallet/) |

- **Same type in, same type out.** Pass a pandas or polars DataFrame and get the same type back (built on
  [narwhals](https://narwhals-dev.github.io/narwhals/)).
- **Light.** The core needs only narwhals. numpy, SciPy and matplotlib are optional extras.
- **Checked against the originals:** lifetimes, lifelines, DoubleML, EconML and published estimates.
  [How it was tested](https://homodigitus.github.io/custlytics/about/validation/)
- **Open about limits.** The guides say when a method does not work, with numbers from real data.

## Install

```bash
pip install "custlytics[polars]"                          # or [pandas]
pip install "custlytics[polars,clv,causal,wallet,plot]"   # everything
```

Requires Python 3.12+.

## Quickstart

```python
import custlytics as cl
from custlytics.clv import BetaGeoFitter, GammaGammaFitter, predict_clv
from custlytics.plotting import plot_cohort_retention

tx = cl.generate_transactions(n_customers=1_000, backend="polars")  # customer_id, date, amount

cl.kpis(tx, "customer_id", "date", "amount")
segments = cl.rfm(tx, "customer_id", "date", "amount")  # ... | rfm_score | segment
plot_cohort_retention(cl.cohort_retention(tx, "customer_id", "date"))

summary = cl.summary_data_from_transaction_data(tx, "customer_id", "date", "amount", freq="W")
purchases, value = BetaGeoFitter().fit(summary), GammaGammaFitter().fit(summary)
predict_clv(summary, purchases, value, time=12, freq="W")  # ... | p_alive | clv
```

<img alt="Cohort retention heatmap" src="https://raw.githubusercontent.com/homodigitus/custlytics/main/assets/cohort-retention.png" width="720">

Coming from lifetimes? Most code needs only
[new imports](https://homodigitus.github.io/custlytics/about/lifetimes/).

## Development

```bash
uv sync --all-extras
uv run pytest                                # every test runs on pandas and polars
uv run ruff check . && uv run mypy src

uv run --group docs zensical serve           # preview the docs
uv run python scripts/run_docs.py --update   # refresh outputs and figures in the docs
```

Bug reports and ideas are welcome in the
[issues](https://github.com/homodigitus/custlytics/issues).

## Support

custlytics is free and open source. If it saves you time, you can buy me a coffee:

<a href="https://buymeacoffee.com/mozturkmen"><img alt="Buy me a coffee" src="https://img.shields.io/badge/Buy%20me%20a%20coffee-FFDD00?logo=buymeacoffee&logoColor=black"></a>

## License

MIT
