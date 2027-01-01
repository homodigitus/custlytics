"""Probabilistic customer lifetime value: BG/NBD, Pareto/NBD and Gamma-Gamma.

Install with ``pip install "custlytics[clv]"`` (adds numpy and scipy).

The models follow Fader, Hardie & Lee (2005) "Counting Your Customers the Easy Way" (BG/NBD),
Schmittlein, Morrison & Colombo (1987) "Counting Your Customers" (Pareto/NBD) and Fader, Hardie &
Lee (2005) "RFM and CLV: Using Iso-Value Curves" (Gamma-Gamma). Method names match ``lifetimes``
so existing code ports with minimal changes. Inputs are the output of
:func:`custlytics.summary_data_from_transaction_data` (pandas or polars) or plain arrays.

Typical flow::

    summary = cl.summary_data_from_transaction_data(tx, "customer_id", "date", "amount", freq="W")
    bgf = BetaGeoFitter().fit(summary)
    ggf = GammaGammaFitter().fit(summary)
    scores = predict_clv(summary, bgf, ggf, time=12, freq="W")  # same freq as the summary
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar, Self

try:
    import numpy as np
    from numpy.typing import ArrayLike, NDArray
    from scipy.optimize import minimize
    from scipy.special import expit, gammaln, hyp2f1
except ImportError as e:  # pragma: no cover
    raise ImportError('custlytics.clv needs numpy and scipy: pip install "custlytics[clv]"') from e

import narwhals as nw
from narwhals.typing import IntoDataFrameT

Array = NDArray[np.float64]

# Months-per-period factor used when summing CLV month by month (same as lifetimes).
_MONTH_FACTOR = {"D": 30.0, "W": 4.345, "M": 1.0}


class ConvergenceError(RuntimeError):
    """Raised when the maximum likelihood optimisation fails."""


def _arr(x: ArrayLike) -> Array:
    return np.asarray(x, dtype=np.float64)


def _columns(summary: Any, *cols: str) -> list[Array]:
    """Extract columns from a pandas/polars frame as float arrays.

    Falls back to ``<name>_cal`` so the output of ``calibration_and_holdout_data`` can be
    passed to ``fit`` directly.
    """
    frame = nw.from_native(summary, eager_only=True)
    cols = tuple(
        c if c in frame.columns or f"{c}_cal" not in frame.columns else f"{c}_cal" for c in cols
    )
    missing = [c for c in cols if c not in frame.columns]
    if missing:
        raise KeyError(f"Missing column(s): {missing}. Available: {frame.columns}")
    return [_arr(frame[c].to_numpy()) for c in cols]


def _fit_log_params(
    neg_ll: Any, n_params: int, initial: ArrayLike | None, penalizer_coef: float
) -> Array:
    """Minimise a negative log-likelihood over log-parameters (keeps them positive)."""
    x0 = np.log(_arr(initial)) if initial is not None else np.zeros(n_params)

    def objective(log_params: Array) -> float:
        params = np.exp(log_params)
        return float(neg_ll(params) + penalizer_coef * np.sum(params**2))

    res = minimize(objective, x0, method="BFGS")
    if not res.success or not np.all(np.isfinite(res.x)):
        # Gradient-free fallback for awkward likelihood surfaces.
        res = minimize(objective, x0, method="Nelder-Mead", options={"maxiter": 20_000})
    if not res.success or not np.all(np.isfinite(res.x)):
        raise ConvergenceError(f"Optimisation failed: {res.message}")
    return np.exp(res.x)


def _month_factor(freq: str | None) -> float:
    """Model periods per month. ``freq`` is mandatory: a wrong unit silently scales CLV."""
    if freq is None:
        raise ValueError(
            "freq is required: pass the time unit of recency and T, i.e. the freq used in "
            'summary_data_from_transaction_data ("D" unless you set it)'
        )
    if freq not in _MONTH_FACTOR:
        raise ValueError(f"freq must be one of {sorted(_MONTH_FACTOR)}, got {freq!r}")
    return _MONTH_FACTOR[freq]


# --------------------------------------------------------------------------- shared base


@dataclass
class TransactionModel(ABC):
    """Common interface of the purchase-count models (BG/NBD and Pareto/NBD)."""

    penalizer_coef: float = 0.0
    params_: dict[str, float] | None = None
    log_likelihood_: float | None = None

    _names: ClassVar[tuple[str, ...]] = ()

    def fit(
        self,
        summary: Any = None,
        *,
        frequency: ArrayLike | None = None,
        recency: ArrayLike | None = None,
        T: ArrayLike | None = None,
        initial_params: ArrayLike | None = None,
    ) -> Self:
        """Fit on a summary frame (``frequency, recency, T`` columns) or on arrays.

        ``log_likelihood_`` is the mean per customer, so models fitted on the same data can be
        compared directly.
        """
        x, t_x, T_ = self._inputs(summary, frequency, recency, T)
        if np.any((x > 0) & (t_x <= 0)) or np.any(t_x > T_):
            raise ValueError("Need 0 < recency <= T for customers with frequency > 0")

        def neg_ll(params: Array) -> float:
            return -float(np.mean(self._log_likelihood(params, x, t_x, T_)))

        params = _fit_log_params(neg_ll, len(self._names), initial_params, self.penalizer_coef)
        self.params_ = {k: float(v) for k, v in zip(self._names, params, strict=True)}
        self.log_likelihood_ = -neg_ll(params)
        return self

    @abstractmethod
    def _log_likelihood(self, params: Array, x: Array, t_x: Array, T: Array) -> Array: ...

    @abstractmethod
    def conditional_expected_number_of_purchases_up_to_time(
        self, t: ArrayLike, frequency: ArrayLike, recency: ArrayLike, T: ArrayLike
    ) -> Array:
        """Expected purchases in the next ``t`` periods for a customer with this history."""

    @abstractmethod
    def conditional_probability_alive(
        self, frequency: ArrayLike, recency: ArrayLike, T: ArrayLike
    ) -> Array:
        """Probability the customer is still active at the end of the observation window."""

    @abstractmethod
    def expected_number_of_purchases_up_to_time(self, t: ArrayLike) -> Array:
        """Expected purchases within ``t`` periods for a newly acquired customer."""

    def predict(
        self, t: ArrayLike, frequency: ArrayLike, recency: ArrayLike, T: ArrayLike
    ) -> Array:
        """Alias of :meth:`conditional_expected_number_of_purchases_up_to_time`."""
        return self.conditional_expected_number_of_purchases_up_to_time(t, frequency, recency, T)

    def _params(self) -> tuple[float, ...]:
        if self.params_ is None:
            raise RuntimeError("Model is not fitted yet. Call fit() first.")
        return tuple(self.params_[k] for k in self._names)

    @staticmethod
    def _inputs(summary: Any, frequency: Any, recency: Any, T: Any) -> tuple[Array, Array, Array]:
        if summary is not None:
            x, t_x, T_ = _columns(summary, "frequency", "recency", "T")
            return x, t_x, T_
        if frequency is None or recency is None or T is None:
            raise ValueError("Pass a summary frame or all of frequency, recency and T")
        return _arr(frequency), _arr(recency), _arr(T)


# --------------------------------------------------------------------------- BG/NBD


@dataclass
class BetaGeoFitter(TransactionModel):
    """BG/NBD model of repeat-purchase behaviour.

    Purchases follow a Poisson process with a Gamma(r, alpha) distributed rate; after each
    purchase a customer drops out with probability p ~ Beta(a, b).

    Parameters
    ----------
    penalizer_coef:
        L2 penalty on the parameters. Use a small value (e.g. 0.001) when the fit is unstable.
    """

    _names: ClassVar[tuple[str, ...]] = ("r", "alpha", "a", "b")

    def _log_likelihood(self, params: Array, x: Array, t_x: Array, T: Array) -> Array:
        r, alpha, a, b = params
        a1 = gammaln(r + x) - gammaln(r) + r * np.log(alpha)
        a2 = gammaln(a + b) + gammaln(b + x) - gammaln(b) - gammaln(a + b + x)
        a3 = -(r + x) * np.log(alpha + T)
        with np.errstate(divide="ignore", invalid="ignore"):
            a4 = np.log(a) - np.log(b + x - 1) - (r + x) * np.log(alpha + t_x)
        a4 = np.where(x > 0, a4, -np.inf)
        return np.asarray(a1 + a2 + np.logaddexp(a3, a4), dtype=np.float64)

    def conditional_expected_number_of_purchases_up_to_time(
        self, t: ArrayLike, frequency: ArrayLike, recency: ArrayLike, T: ArrayLike
    ) -> Array:
        """Expected purchases in the next ``t`` periods for a customer with this history."""
        r, alpha, a, b = self._params()
        t, x, t_x, T_ = _arr(t), _arr(frequency), _arr(recency), _arr(T)
        _a, _b, _c = r + x, b + x, a + b + x - 1
        z = t / (alpha + T_ + t)
        with np.errstate(divide="ignore", invalid="ignore"):
            ln_hyp = np.log(hyp2f1(_a, _b, _c, z))
            # Euler transformation keeps the hypergeometric term finite for large t.
            ln_hyp_alt = np.log(hyp2f1(_c - _a, _c - _b, _c, z)) + (_c - _a - _b) * np.log(1 - z)
        ln_hyp = np.where(np.isfinite(ln_hyp), ln_hyp, ln_hyp_alt)
        first = (a + b + x - 1) / (a - 1)
        second = 1 - np.exp(ln_hyp + (r + x) * np.log((alpha + T_) / (alpha + t + T_)))
        denom = 1 + (x > 0) * (a / (b + x - 1)) * ((alpha + T_) / (alpha + t_x)) ** (r + x)
        return np.asarray(first * second / denom, dtype=np.float64)

    def conditional_probability_alive(
        self, frequency: ArrayLike, recency: ArrayLike, T: ArrayLike
    ) -> Array:
        """Probability the customer is still active at the end of the observation window."""
        r, alpha, a, b = self._params()
        x, t_x, T_ = _arr(frequency), _arr(recency), _arr(T)
        log_div = (r + x) * np.log((alpha + T_) / (alpha + t_x)) + np.log(
            a / (b + np.maximum(x, 1) - 1)
        )
        return np.where(x == 0, 1.0, expit(-log_div))

    def expected_number_of_purchases_up_to_time(self, t: ArrayLike) -> Array:
        """Expected purchases within ``t`` periods for a newly acquired customer."""
        r, alpha, a, b = self._params()
        t = _arr(t)
        hyp = hyp2f1(r, b, a + b - 1, t / (alpha + t))
        return np.asarray(
            (a + b - 1) / (a - 1) * (1 - hyp * (alpha / (alpha + t)) ** r), dtype=np.float64
        )


# --------------------------------------------------------------------------- Pareto/NBD


@dataclass
class ParetoNBDFitter(TransactionModel):
    """Pareto/NBD model of repeat-purchase behaviour.

    Purchases follow a Poisson process with a Gamma(r, alpha) distributed rate; each customer's
    lifetime is exponential with a Gamma(s, beta) distributed dropout rate. Unlike BG/NBD,
    customers can drop out at any time, so one-time buyers can also be inactive.

    Parameters
    ----------
    penalizer_coef:
        L2 penalty on the parameters. Use a small value (e.g. 0.001) when the fit is unstable.
    """

    _names: ClassVar[tuple[str, ...]] = ("r", "alpha", "s", "beta")

    @staticmethod
    def _log_dropout_integral(params: Array, x: Array, t_x: Array, T: Array) -> Array:
        """Log of ``s * integral from t_x to T of (alpha + u)^-(r + x) (beta + u)^-(s + 1) du``."""
        r, alpha, s, beta = params
        n = r + s + x
        # Expand around the larger scale so the hypergeometric argument stays in [0, 1).
        big, small = max(alpha, beta), min(alpha, beta)
        other = r + x if alpha >= beta else np.full_like(x, s + 1)

        def log_tail(u: Array) -> Array:
            # Integral from u to infinity. The Euler-transformed 2F1(1, other; n + 1; z) has
            # only positive terms and does not overflow for frequent buyers.
            z = (big - small) / (big + u)
            log_scale = -other * np.log(big + u) - (n - other) * np.log(small + u)
            return np.asarray(log_scale + np.log(hyp2f1(1.0, other, n + 1, z)) - np.log(n))

        upper, lower = log_tail(t_x), log_tail(T)
        with np.errstate(divide="ignore"):
            diff = upper + np.log(-np.expm1(np.minimum(lower - upper, 0.0)))
        return np.asarray(np.log(s) + diff, dtype=np.float64)

    def _log_likelihood(self, params: Array, x: Array, t_x: Array, T: Array) -> Array:
        r, alpha, s, beta = params
        alive = -(r + x) * np.log(alpha + T) - s * np.log(beta + T)
        dropped = self._log_dropout_integral(params, x, t_x, T)
        const = gammaln(r + x) - gammaln(r) + r * np.log(alpha) + s * np.log(beta)
        return np.asarray(const + np.logaddexp(alive, dropped), dtype=np.float64)

    def conditional_probability_alive(
        self, frequency: ArrayLike, recency: ArrayLike, T: ArrayLike
    ) -> Array:
        """Probability the customer is still active at the end of the observation window."""
        params = self._params()
        r, alpha, s, beta = params
        x, t_x, T_ = np.broadcast_arrays(_arr(frequency), _arr(recency), _arr(T))
        alive = -(r + x) * np.log(alpha + T_) - s * np.log(beta + T_)
        dropped = self._log_dropout_integral(np.array(params), x, t_x, T_)
        return np.asarray(expit(alive - dropped), dtype=np.float64)

    def conditional_expected_number_of_purchases_up_to_time(
        self, t: ArrayLike, frequency: ArrayLike, recency: ArrayLike, T: ArrayLike
    ) -> Array:
        """Expected purchases in the next ``t`` periods for a customer with this history."""
        r, alpha, s, beta = self._params()
        t, x, T_ = _arr(t), _arr(frequency), _arr(T)
        p_alive = self.conditional_probability_alive(frequency, recency, T)
        rate = (r + x) / (alpha + T_)
        return np.asarray(p_alive * rate * self._expected_active_time(t, beta + T_, s))

    def expected_number_of_purchases_up_to_time(self, t: ArrayLike) -> Array:
        """Expected purchases within ``t`` periods for a newly acquired customer."""
        r, alpha, s, beta = self._params()
        return np.asarray(r / alpha * self._expected_active_time(_arr(t), _arr(beta), s))

    @staticmethod
    def _expected_active_time(t: Array, scale: Array, s: float) -> Array:
        """Expected time alive within ``t`` periods; continuous through ``s = 1``."""
        log_growth = np.log1p(t / scale)
        if abs(s - 1) < 1e-9:
            return np.asarray(scale * log_growth)
        return np.asarray(-scale * np.expm1(-(s - 1) * log_growth) / (s - 1))


# --------------------------------------------------------------------------- Gamma-Gamma


@dataclass
class GammaGammaFitter:
    """Gamma-Gamma model of average transaction value.

    Fit only on customers with at least one repeat purchase; the model assumes spend is
    independent of purchase frequency (check with a correlation before relying on it).
    """

    penalizer_coef: float = 0.0
    params_: dict[str, float] | None = None
    log_likelihood_: float | None = None

    def fit(
        self,
        summary: Any = None,
        *,
        frequency: ArrayLike | None = None,
        monetary_value: ArrayLike | None = None,
        initial_params: ArrayLike | None = None,
    ) -> GammaGammaFitter:
        """Fit on a summary frame or arrays. Customers with frequency 0 are skipped."""
        if summary is not None:
            x, m = _columns(summary, "frequency", "monetary_value")
        elif frequency is not None and monetary_value is not None:
            x, m = _arr(frequency), _arr(monetary_value)
        else:
            raise ValueError("Pass a summary frame or both frequency and monetary_value")
        keep = x > 0
        x, m = x[keep], m[keep]
        if np.any(m <= 0):
            raise ValueError("monetary_value must be > 0 for customers with frequency > 0")

        def neg_ll(params: Array) -> float:
            p, q, v = params
            ll = (
                gammaln(p * x + q)
                - gammaln(p * x)
                - gammaln(q)
                + q * np.log(v)
                + (p * x - 1) * np.log(m)
                + (p * x) * np.log(x)
                - (p * x + q) * np.log(x * m + v)
            )
            return -float(np.mean(ll))

        p, q, v = _fit_log_params(neg_ll, 3, initial_params, self.penalizer_coef)
        self.params_ = {"p": float(p), "q": float(q), "v": float(v)}
        self.log_likelihood_ = -neg_ll(np.array([p, q, v]))
        return self

    def conditional_expected_average_profit(
        self, frequency: ArrayLike, monetary_value: ArrayLike
    ) -> Array:
        """Expected average transaction value, shrunk towards the population mean."""
        p, q, v = self._params()
        x, m = _arr(frequency), _arr(monetary_value)
        weight = p * x / (p * x + q - 1)
        population_mean = v * p / (q - 1)
        return np.asarray((1 - weight) * population_mean + weight * m, dtype=np.float64)

    def customer_lifetime_value(
        self,
        transaction_model: TransactionModel,
        frequency: ArrayLike,
        recency: ArrayLike,
        T: ArrayLike,
        monetary_value: ArrayLike,
        time: int = 12,
        discount_rate: float = 0.01,
        freq: str | None = None,
    ) -> Array:
        """Discounted CLV over ``time`` months.

        ``freq`` is the unit of recency/T ("D", "W" or "M") and must be given explicitly
        (lifetimes assumes "D"); ``discount_rate`` is monthly.
        """
        factor = _month_factor(freq)
        avg_value = self.conditional_expected_average_profit(frequency, monetary_value)
        clv = np.zeros_like(avg_value)
        for month in range(1, time + 1):
            t = month * factor
            n = transaction_model.predict(t, frequency, recency, T) - transaction_model.predict(
                t - factor, frequency, recency, T
            )
            clv += avg_value * n / (1 + discount_rate) ** month
        return clv

    def _params(self) -> tuple[float, float, float]:
        if self.params_ is None:
            raise RuntimeError("Model is not fitted yet. Call fit() first.")
        p = self.params_
        return p["p"], p["q"], p["v"]


# --------------------------------------------------------------------------- frame API


def predict_clv(
    summary: IntoDataFrameT,
    transaction_model: TransactionModel,
    value_model: GammaGammaFitter | None = None,
    *,
    time: int = 12,
    discount_rate: float = 0.01,
    freq: str | None = None,
) -> IntoDataFrameT:
    """Add per-customer predictions to a summary frame (pandas or polars in, same type out).

    Adds ``p_alive`` and ``expected_purchases`` (over ``time`` months). With a fitted
    ``value_model`` and a ``monetary_value`` column also adds ``expected_avg_value`` and ``clv``.

    ``freq`` is required and must equal the ``freq`` the summary was built with ("D" or "W").
    """
    horizon = time * _month_factor(freq)
    frame = nw.from_native(summary, eager_only=True)
    x, t_x, T_ = _columns(summary, "frequency", "recency", "T")
    native = nw.get_native_namespace(frame)
    new: dict[str, Array] = {
        "p_alive": transaction_model.conditional_probability_alive(x, t_x, T_),
        "expected_purchases": transaction_model.predict(horizon, x, t_x, T_),
    }
    if value_model is not None:
        (m,) = _columns(summary, "monetary_value")
        new["expected_avg_value"] = value_model.conditional_expected_average_profit(x, m)
        new["clv"] = value_model.customer_lifetime_value(
            transaction_model, x, t_x, T_, m, time=time, discount_rate=discount_rate, freq=freq
        )
    cols = [nw.new_series(k, v, nw.Float64, backend=native) for k, v in new.items()]
    return frame.with_columns(*cols).to_native()
