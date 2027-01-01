# How it was tested

Every release runs the test suite on Python 3.12, 3.13 and 3.14, with pandas and polars. Results were also
compared with established packages, published numbers and real data.

| Part | Compared with | Result |
| --- | --- | --- |
| Customer summary | lifetimes, 1,000 simulated customers | identical |
| BG/NBD, Gamma-Gamma | lifetimes on CDNOW | parameters, predictions and CLV within 0.1% |
| Pareto/NBD | published CDNOW estimates, lifetimes | same parameters and log-likelihood |
| Kaplan-Meier | lifelines on CDNOW and UCI Online Retail | equal up to rounding error |
| Campaign effects | DoubleML, simulations | agree; 95% intervals cover the truth 93-96% of the time |
| Uplift model | EconML | agrees |
| Share of wallet | simulations with known wallets | recovers them if `average_share` is right |

## A hard test: LaLonde

In this job training study, a real experiment gives the answer: participants earned $1,794 more. Replace
the experiment's control group with people from an unrelated survey and the task becomes hard:

| Method | Estimated effect |
| --- | --- |
| Experiment | +$1,794 |
| Comparing averages with the survey group | -$8,498 |
| `campaign_effect(..., randomized=False, estimand="att")` | about +$1,300 |

Adjustment gets much closer, but it is not exact. A random control group is still better.

## Where methods fell short

- **Churn threshold:** 42% of UCI customers labelled as churned came back within about three months.
  [Details](../guides/churn.md#who-has-gone-quiet)
- **CLV:** on UCI Online Retail, neither purchase model beat a naive forecast.
  [Details](../guides/clv.md#keep-in-mind)
- **Uplift:** targeting hardly beat random for one of two mailings in the Hillstrom test.
  [Details](../guides/uplift.md#keep-in-mind)
- **Share of wallet:** no reliable gain without an outside signal of wallet size.
  [Details](../guides/wallet.md#does-it-help)
