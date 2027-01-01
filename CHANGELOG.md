# Changelog

## 0.4.0

No breaking changes.

### Added

- `time_to_repeat`: days from first to second purchase.
- `churn_labels`: inactivity-based churn with a given or data-driven threshold.
- `kaplan_meier`: survival curves with confidence intervals, optionally per group.
- `plotting.plot_survival`.

## 0.3.0

### Changed (results or calls differ from 0.2.0)

- `rfm`: customers with equal values now always get equal scores. Ties used to be broken by customer
  id. Scores and segments change for data with many ties, and score groups can differ in size.
- `predict_clv` and `GammaGammaFitter.customer_lifetime_value`: `freq` is now required. It used to
  default to `"D"`, which silently inflated CLV when the summary was weekly.

### Added

- `clv.ParetoNBDFitter`.
- `calibration_and_holdout_data`, `diagnostics.evaluate_holdout`, `diagnostics.holdout_by_frequency`.
- `plotting` module (`custlytics[plot]`): cohort heatmap, RFM segments, holdout comparison.

## 0.2.0

- BG/NBD and Gamma-Gamma models, `predict_clv`.

## 0.1.0

- RFM, cohorts, KPIs, lifetimes-style summary.
