---
title: Customer analytics for pandas and polars
hide:
  - navigation
  - toc
---

<img class="home-logo" src="img/logo-light.svg#only-light" alt="custlytics">
<img class="home-logo" src="img/logo-dark.svg#only-dark" alt="custlytics">

# Customer analytics for pandas and polars

Turn a list of orders into answers about your customers. Pass a pandas or polars DataFrame and get
the same type back.

```bash
pip install "custlytics[polars,clv,causal,wallet,plot]"
```

[Get started](getting-started.md){ .md-button .md-button--primary }
[View on GitHub](https://github.com/homodigitus/custlytics){ .md-button }

## What do you want to know?

| Question | Guide | Main function |
| --- | --- | --- |
| Who are my best customers, and who is slipping away? | [Segment customers](guides/rfm.md) | `rfm` |
| Do newer customers stay longer than older ones? | [Retention by cohort](guides/cohorts.md) | `cohort_retention` |
| How many new customers come back, and how fast? | [Churn and repeat purchases](guides/churn.md) | `time_to_repeat`, `kaplan_meier` |
| What will a customer be worth next year? | [Customer lifetime value](guides/clv.md) | `predict_clv` |
| Did the campaign work, and for whom? | [Campaign effects and uplift](guides/uplift.md) | `campaign_effect`, `UpliftModel` |
| Who buys more from competitors? | [Share of wallet](guides/wallet.md) | `WalletModel` |

## Why custlytics?

- **Light.** The core needs only [narwhals](https://narwhals-dev.github.io/narwhals/). numpy, SciPy
  and matplotlib are optional extras.
- **Checked against the originals.** Results are compared with lifetimes, lifelines, DoubleML, EconML
  and published estimates. See [how it was tested](about/validation.md).
- **Open about limits.** Every guide says when a method does not work, with numbers from real data.

## Support the project

custlytics is free and open source. If it saves you time, you can
[buy me a coffee](https://buymeacoffee.com/mozturkmen). A star on
[GitHub](https://github.com/homodigitus/custlytics) or a bug report helps just as much.
