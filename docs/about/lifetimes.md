# Coming from lifetimes

[lifetimes](https://github.com/CamDavidsonPilon/lifetimes) is no longer maintained. custlytics keeps its
method names for the purchase and value models, so most code needs only new imports.

| lifetimes | custlytics |
| --- | --- |
| `lifetimes.BetaGeoFitter` | `custlytics.clv.BetaGeoFitter` |
| `lifetimes.ParetoNBDFitter` | `custlytics.clv.ParetoNBDFitter` |
| `lifetimes.GammaGammaFitter` | `custlytics.clv.GammaGammaFitter` |
| `lifetimes.utils.summary_data_from_transaction_data` | `custlytics.summary_data_from_transaction_data` |
| `lifetimes.utils.calibration_and_holdout_data` | `custlytics.calibration_and_holdout_data` |

```python
import custlytics as cl
from custlytics.clv import BetaGeoFitter

tx = cl.generate_transactions(backend="pandas")
summary = cl.summary_data_from_transaction_data(
    tx, "customer_id", "date", "amount"
)

bgf = BetaGeoFitter(penalizer_coef=0.0)
bgf.fit(
    frequency=summary["frequency"], recency=summary["recency"], T=summary["T"]
)
```

## What is different

- `fit` takes a summary frame, or arrays **by keyword** (`frequency=`, `recency=`, `T=`).
- `customer_lifetime_value` requires `freq`. lifetimes assumes days if you leave it out.
- `summary_data_from_transaction_data` returns the customer id as a column, not as the index. `freq` is
  `"D"` or `"W"`.
- `params_` is a dictionary, and `log_likelihood_` is the mean per customer.
- `monetary_value_holdout` is the mean per purchase day, like `monetary_value_cal`. lifetimes averages
  over single transactions.
- Other lifetimes models, such as `ModifiedBetaGeoFitter` and `BetaGeoBetaBinomFitter`, are not included.
