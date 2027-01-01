"""Campaign effects and uplift: did it work, and for whom? (needs ``custlytics[causal]``)

* :func:`campaign_effect`   average effect with a confidence interval
* :func:`covariate_balance` were treated and control customers comparable?
* :class:`UpliftModel`      expected effect per customer
* :func:`uplift_by_group`, :func:`uplift_curve`  does the ranking hold on a randomized test?

Effects are estimated with cross-fitted doubly robust scores (AIPW, the interactive model of
double machine learning: Robins et al. 1994; Chernozhukov et al. 2018). Customer-level effects
use the DR-learner (Kennedy 2023). The default learners are linear and need only numpy; any
estimator with scikit-learn's ``fit`` / ``predict`` / ``predict_proba`` can replace them.
"""

from __future__ import annotations

import copy
import warnings
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Any, Literal

try:
    import numpy as np
    from numpy.typing import NDArray
except ImportError as e:  # pragma: no cover
    raise ImportError('custlytics.causal needs numpy: pip install "custlytics[causal]"') from e

import narwhals as nw
from narwhals.typing import IntoDataFrameT

from custlytics._utils import same_backend, to_frame

Array = NDArray[np.float64]

# Propensities are clipped to this range so that single customers cannot dominate the estimate.
_MIN_PROPENSITY = 0.01


# --------------------------------------------------------------------------- input


def _numeric(frame: nw.DataFrame[Any], col: str) -> Array:
    dtype = frame[col].dtype
    if not (dtype.is_numeric() or dtype == nw.Boolean):
        raise TypeError(f"Column {col!r} must be numeric or boolean, got {dtype}; encode it first")
    values = np.asarray(frame[col].cast(nw.Float64).to_numpy(), dtype=np.float64)
    bad = int(np.sum(~np.isfinite(values)))
    if bad:
        raise ValueError(f"Column {col!r} has {bad} missing or infinite values; fill or drop them")
    return values


def _treatment(frame: nw.DataFrame[Any], col: str) -> Array:
    d = _numeric(frame, col)
    if not np.all((d == 0) | (d == 1)):
        raise ValueError(f"Column {col!r} must contain only 0/1 or False/True")
    if d.sum() < 2 or (1 - d).sum() < 2:
        raise ValueError("Need at least 2 treated and 2 control customers")
    return d


def _matrix(frame: nw.DataFrame[Any], cols: list[str]) -> Array:
    return np.column_stack([_numeric(frame, c) for c in cols])


# --------------------------------------------------------------------------- default learners


class _Linear:
    """Least squares on standardized columns."""

    def fit(self, X: Array, y: Array) -> _Linear:
        self._mean, scale = X.mean(axis=0), X.std(axis=0)
        self._scale = np.where(scale > 0, scale, 1.0)
        self._coef = np.linalg.lstsq(self._design(X), y, rcond=None)[0]
        return self

    def _design(self, X: Array) -> Array:
        return np.column_stack([np.ones(len(X)), (X - self._mean) / self._scale])

    def predict(self, X: Array) -> Array:
        return np.asarray(self._design(X) @ self._coef, dtype=np.float64)


class _Logistic(_Linear):
    """Logistic regression with a unit ridge penalty, as in scikit-learn's default."""

    def fit(self, X: Array, y: Array) -> _Logistic:
        self._mean, scale = X.mean(axis=0), X.std(axis=0)
        self._scale = np.where(scale > 0, scale, 1.0)
        Z = self._design(X)
        penalty = np.ones(Z.shape[1])
        penalty[0] = 0.0

        def loss(b: Array) -> float:
            eta = Z @ b
            return float(np.sum(np.logaddexp(0, eta) - y * eta) + 0.5 * np.sum(penalty * b**2))

        b = np.zeros(Z.shape[1])
        b[0] = np.log(y.mean() / (1 - y.mean()))
        for _ in range(100):
            p = _sigmoid(Z @ b)
            gradient = Z.T @ (p - y) + penalty * b
            hessian = (Z * (p * (1 - p))[:, None]).T @ Z + np.diag(penalty + 1e-10)
            step = np.linalg.solve(hessian, gradient)
            size = 1.0
            while loss(b - size * step) > loss(b) + 1e-12 and size > 1e-8:
                size /= 2
            b = b - size * step
            if np.max(np.abs(size * step)) < 1e-9:
                break
        self._coef = b
        return self

    def predict_proba(self, X: Array) -> Array:
        p = _sigmoid(self._design(X) @ self._coef)
        return np.column_stack([1 - p, p])


def _sigmoid(eta: Array) -> Array:
    return np.asarray(1 / (1 + np.exp(-np.clip(eta, -500, 500))), dtype=np.float64)


def _fit_predict(model: Any, X: Array, y: Array, X_new: Array) -> Array:
    if np.all(y == y[0]):  # e.g. nobody in this fold bought; classifiers refuse one class
        return np.full(len(X_new), y[0])
    fitted = copy.deepcopy(model)
    fitted.fit(X, y)
    return _predict(fitted, X_new)


def _predict(fitted: Any, X: Array) -> Array:
    if hasattr(fitted, "predict_proba"):
        return np.asarray(fitted.predict_proba(X), dtype=np.float64)[:, 1]
    return np.asarray(fitted.predict(X), dtype=np.float64)


# --------------------------------------------------------------------------- doubly robust core


@dataclass
class _Nuisance:
    """Out-of-fold predictions: outcome without/with treatment and treatment probability."""

    g0: Array
    g1: Array
    e: Array


def _cross_fit(
    X: Array,
    d: Array,
    y: Array,
    *,
    randomized: bool,
    outcome_model: Any,
    propensity_model: Any,
    n_folds: int,
    seed: int,
    estimand: str = "ate",
) -> _Nuisance:
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2")
    if min(d.sum(), (1 - d).sum()) < 2 * n_folds:
        raise ValueError(f"Need at least {2 * n_folds} treated and control customers each")
    # Folds are stratified by treatment so every training set contains both groups.
    rng = np.random.default_rng(seed)
    fold = np.empty(len(d), dtype=int)
    for arm in (0, 1):
        index = rng.permutation(np.flatnonzero(d == arm))
        fold[index] = np.arange(len(index)) % n_folds

    g0, g1 = np.empty(len(d)), np.empty(len(d))
    e = np.full(len(d), d.mean())
    for k in range(n_folds):
        test, train = fold == k, fold != k
        for arm, g in ((0, g0), (1, g1)):
            use = train & (d == arm)
            g[test] = _fit_predict(outcome_model or _Linear(), X[use], y[use], X[test])
        if not randomized:
            e[test] = _fit_predict(propensity_model or _Logistic(), X[train], d[train], X[test])

    if not randomized:
        # For the effect on the treated, controls who would never be treated simply get almost no
        # weight; only treated customers without a comparable control are a problem.
        lowest = 0.0 if estimand == "att" else _MIN_PROPENSITY
        extreme = np.mean((e < lowest) | (e > 1 - _MIN_PROPENSITY))
        if extreme > 0.01:
            warnings.warn(
                f"{extreme:.0%} of customers were almost certain to get (or not get) the campaign. "
                "Hardly anybody comparable exists in the other group, so the estimate relies on "
                "extrapolation. Consider restricting the data to comparable customers.",
                stacklevel=3,
            )
        e = np.clip(e, lowest, 1 - _MIN_PROPENSITY)
    return _Nuisance(g0, g1, e)


def _check_design(randomized: bool, covariates: list[str] | None) -> None:
    if not randomized and not covariates:
        raise ValueError(
            "Without randomization, covariates are required: list everything known before the "
            "campaign that influenced both who was targeted and the outcome"
        )


# --------------------------------------------------------------------------- average effect


def campaign_effect(
    data: Any,
    treatment_col: str,
    outcome_col: str,
    covariates: list[str] | None = None,
    *,
    randomized: bool,
    estimand: Literal["ate", "att"] = "ate",
    outcome_model: Any = None,
    propensity_model: Any = None,
    n_folds: int = 5,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, float]:
    """Average effect of a campaign on an outcome, with a confidence interval.

    Parameters
    ----------
    data:
        One row per customer, treated and control, including those who did not buy. See
        :func:`custlytics.campaign_data`.
    covariates:
        Numeric columns known before the campaign. Never use anything the campaign could have
        changed. Optional if randomized, where they only make the estimate more precise.
    randomized:
        True only if chance decided who was treated (a random control group). If False, the
        estimate is adjusted for ``covariates`` and is only right if they capture everything that
        influenced both targeting and the outcome. No method can check that from the data.
    estimand:
        ``"ate"``: effect if everybody were treated instead of nobody. ``"att"``: effect on those
        who were treated, often the better question for targeted campaigns.
    outcome_model, propensity_model:
        Estimators with the scikit-learn interface, copied before fitting. Classifiers
        (``predict_proba``) are fine for 0/1 outcomes. Defaults are linear and logistic
        regression; pass e.g. gradient boosting if relations are clearly non-linear.

    Returns
    -------
    dict
        ``effect``, ``std_error``, ``ci_lower``, ``ci_upper``, ``p_value``, ``control_mean``
        (expected outcome without the campaign), ``relative_effect``, ``n_treated`` and
        ``n_control``. Intervals use the normal approximation.
    """
    _check_design(randomized, covariates)
    if estimand not in ("ate", "att"):
        raise ValueError(f"estimand must be 'ate' or 'att', got {estimand!r}")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    frame = to_frame(data, [treatment_col, outcome_col, *(covariates or [])])
    d, y = _treatment(frame, treatment_col), _numeric(frame, outcome_col)
    n1, n0 = int(d.sum()), int((1 - d).sum())

    if not covariates:
        treated, control = y[d == 1], y[d == 0]
        effect = float(treated.mean() - control.mean())
        baseline = float(control.mean())
        se = float(np.sqrt(treated.var(ddof=1) / n1 + control.var(ddof=1) / n0))
    else:
        nuisance = _cross_fit(
            _matrix(frame, covariates),
            d,
            y,
            randomized=randomized,
            outcome_model=outcome_model,
            propensity_model=propensity_model,
            n_folds=n_folds,
            seed=seed,
            estimand=estimand,
        )
        effect, baseline, se = _average(nuisance, d, y, estimand)

    normal = NormalDist()
    z = normal.inv_cdf(0.5 + confidence / 2)
    p_value = 2 * (1 - normal.cdf(abs(effect) / se)) if se > 0 else float("nan")
    return {
        "effect": effect,
        "std_error": se,
        "ci_lower": effect - z * se,
        "ci_upper": effect + z * se,
        "p_value": p_value,
        "control_mean": baseline,
        "relative_effect": effect / baseline if baseline else float("nan"),
        "n_treated": n1,
        "n_control": n0,
    }


def _average(m: _Nuisance, d: Array, y: Array, estimand: str) -> tuple[float, float, float]:
    """Effect, outcome without treatment and standard error from doubly robust scores."""
    n = len(d)
    if estimand == "ate":
        without = m.g0 + (1 - d) * (y - m.g0) / (1 - m.e)
        score = _effect_scores(m, d, y)
        effect = float(score.mean())
        return effect, float(without.mean()), float(score.std(ddof=1) / np.sqrt(n))
    share = d.mean()
    odds = m.e / (1 - m.e)
    score = (d * (y - m.g0) - odds * (1 - d) * (y - m.g0)) / share
    effect = float(score.mean())
    se = float(np.std(score - effect * d / share, ddof=1) / np.sqrt(n))
    return effect, float(y[d == 1].mean()) - effect, se


def _effect_scores(m: _Nuisance, d: Array, y: Array) -> Array:
    """Per-customer scores whose conditional mean is the effect for that customer's covariates."""
    return np.asarray(
        m.g1 - m.g0 + d * (y - m.g1) / m.e - (1 - d) * (y - m.g0) / (1 - m.e), dtype=np.float64
    )


def covariate_balance(
    data: IntoDataFrameT, treatment_col: str, covariates: list[str]
) -> IntoDataFrameT:
    """Compare treated and control customers before the campaign.

    Returns one row per covariate with ``mean_treated``, ``mean_control`` and ``smd``, the
    difference in standard deviations. Values beyond about 0.1 deserve attention: in a randomized
    campaign they hint at a broken assignment, otherwise they show what has to be adjusted for.
    """
    frame = to_frame(data, [treatment_col, *covariates])
    d = _treatment(frame, treatment_col)
    out: dict[str, list[Any]] = {"covariate": [], "mean_treated": [], "mean_control": [], "smd": []}
    for col in covariates:
        x = _numeric(frame, col)
        a, b = x[d == 1], x[d == 0]
        spread = float(np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2))
        gap = float(a.mean() - b.mean())
        out["covariate"].append(col)
        out["mean_treated"].append(float(a.mean()))
        out["mean_control"].append(float(b.mean()))
        out["smd"].append(gap / spread if spread else (0.0 if gap == 0 else float("inf")))
    return same_backend(frame, out).to_native()  # type: ignore[no-any-return]


# --------------------------------------------------------------------------- uplift per customer


@dataclass
class UpliftModel:
    """Expected campaign effect for each customer (DR-learner).

    Parameters
    ----------
    effect_model:
        Regressor for the effect itself. The default is linear: uplift rises or falls steadily
        with each covariate. Flexible models need far more data, because individual effects are
        much noisier than outcomes.
    outcome_model, propensity_model, n_folds, seed:
        As in :func:`campaign_effect`.
    """

    effect_model: Any = None
    outcome_model: Any = None
    propensity_model: Any = None
    n_folds: int = 5
    seed: int = 0
    covariates_: list[str] | None = field(default=None, init=False)
    _fitted: Any = field(default=None, init=False, repr=False)

    def fit(
        self,
        data: Any,
        treatment_col: str,
        outcome_col: str,
        covariates: list[str],
        *,
        randomized: bool,
    ) -> UpliftModel:
        """Fit on one row per customer; ``randomized`` as in :func:`campaign_effect`."""
        if not covariates:
            raise ValueError("covariates are required to tell customers apart")
        frame = to_frame(data, [treatment_col, outcome_col, *covariates])
        d, y = _treatment(frame, treatment_col), _numeric(frame, outcome_col)
        X = _matrix(frame, covariates)
        nuisance = _cross_fit(
            X,
            d,
            y,
            randomized=randomized,
            outcome_model=self.outcome_model,
            propensity_model=self.propensity_model,
            n_folds=self.n_folds,
            seed=self.seed,
        )
        self._fitted = copy.deepcopy(self.effect_model) if self.effect_model else _Linear()
        self._fitted.fit(X, _effect_scores(nuisance, d, y))
        self.covariates_ = list(covariates)
        return self

    def predict(self, data: IntoDataFrameT) -> IntoDataFrameT:
        """Add an ``uplift`` column: the expected change in the outcome if treated."""
        if self.covariates_ is None:
            raise RuntimeError("Model is not fitted yet. Call fit() first.")
        frame = to_frame(data, self.covariates_)
        uplift = np.asarray(self._fitted.predict(_matrix(frame, self.covariates_)), dtype=float)
        native = nw.get_native_namespace(frame)
        return frame.with_columns(  # type: ignore[no-any-return]
            nw.new_series("uplift", uplift, nw.Float64, backend=native)
        ).to_native()


# --------------------------------------------------------------------------- validation


def _ranked(
    data: Any, treatment_col: str, outcome_col: str, uplift_col: str
) -> tuple[nw.DataFrame[Any], Array, Array, Array]:
    frame = to_frame(data, [treatment_col, outcome_col, uplift_col])
    d, y = _treatment(frame, treatment_col), _numeric(frame, outcome_col)
    return frame, d, y, _numeric(frame, uplift_col)


def uplift_by_group(
    data: IntoDataFrameT,
    treatment_col: str,
    outcome_col: str,
    uplift_col: str = "uplift",
    *,
    groups: int = 5,
    confidence: float = 0.95,
) -> IntoDataFrameT:
    """Predicted against actual effect, from the highest-uplift group (1) to the lowest.

    Use a **randomized** campaign and customers the model was **not** fitted on; otherwise the
    result is biased or too optimistic. Customers with equal uplift stay in the same group.

    Columns: ``group``, ``n_treated``, ``n_control``, ``predicted`` (mean uplift), ``actual``
    (difference in means), ``ci_lower``, ``ci_upper``. The last three are missing if a group has
    fewer than 2 treated or control customers.
    """
    if groups < 2:
        raise ValueError("groups must be >= 2")
    frame, d, y, u = _ranked(data, treatment_col, outcome_col, uplift_col)
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    ordered = np.sort(u)
    strictly_higher = len(u) - np.searchsorted(ordered, u, side="right")
    group = strictly_higher * groups // len(u) + 1
    names = ["group", "n_treated", "n_control", "predicted", "actual", "ci_lower", "ci_upper"]
    out: dict[str, list[Any]] = {name: [] for name in names}
    for g in np.unique(group):
        here = group == g
        a, b = y[here & (d == 1)], y[here & (d == 0)]
        actual = lower = upper = None
        if len(a) > 1 and len(b) > 1:
            actual = float(a.mean() - b.mean())
            half = z * float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
            lower, upper = actual - half, actual + half
        row = (int(g), len(a), len(b), float(u[here].mean()), actual, lower, upper)
        for name, value in zip(names, row, strict=True):
            out[name].append(value)
    return same_backend(frame, out).to_native()  # type: ignore[no-any-return]


def uplift_curve(
    data: IntoDataFrameT,
    treatment_col: str,
    outcome_col: str,
    uplift_col: str = "uplift",
    *,
    points: int = 100,
    confidence: float = 0.95,
) -> IntoDataFrameT:
    """Total gain from treating only the customers with the highest predicted uplift.

    Like :func:`uplift_by_group`, this needs a randomized campaign and customers the model was not
    fitted on.

    Columns: ``share`` of customers treated, ``n_customers``, ``gain`` (estimated extra outcome in
    total if exactly these customers were treated), ``ci_lower``, ``ci_upper`` (pointwise) and
    ``gain_random`` (treating the same number at random). Customers with equal uplift are never
    split, so there can be fewer than ``points`` rows.
    """
    if points < 1:
        raise ValueError("points must be >= 1")
    frame, d, y, u = _ranked(data, treatment_col, outcome_col, uplift_col)
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    order = np.argsort(-u, kind="stable")
    d, y, u = d[order], y[order], u[order]
    n = len(u)
    # Positions after which the next customer has a strictly lower uplift.
    ends = np.append(np.flatnonzero(np.diff(u) != 0) + 1, n)
    wanted = np.ceil(np.arange(1, points + 1) * n / points)
    sizes = np.unique(ends[np.searchsorted(ends, wanted)])

    n1, n0 = np.cumsum(d)[sizes - 1], np.cumsum(1 - d)[sizes - 1]
    sizes, n1, n0 = (v[(n1 > 1) & (n0 > 1)] for v in (sizes, n1, n0))

    def moments(weight: Array, count: Array) -> tuple[Array, Array]:
        centre = y.mean()
        mean = np.cumsum(weight * (y - centre))[sizes - 1] / count
        square = np.cumsum(weight * (y - centre) ** 2)[sizes - 1] / count
        return mean, np.maximum(square - mean**2, 0) * count / (count - 1)

    (mean1, var1), (mean0, var0) = moments(d, n1), moments(1 - d, n0)
    gain = sizes * (mean1 - mean0)
    half = z * sizes * np.sqrt(var1 / n1 + var0 / n0)
    share = sizes / n
    columns = {
        "share": share,
        "n_customers": sizes,
        "gain": gain,
        "ci_lower": gain - half,
        "ci_upper": gain + half,
        "gain_random": share * gain[-1],
    }
    out = {
        name: [0, *v.tolist()] if name == "n_customers" else [0.0, *v.tolist()]
        for name, v in columns.items()
    }
    return same_backend(frame, out).to_native()  # type: ignore[no-any-return]
