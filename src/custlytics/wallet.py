"""Share of wallet without survey data (needs ``custlytics[wallet]``).

You see what customers buy from you, not what they buy elsewhere. :class:`WalletModel` splits the
observed purchases into the customer's total purchases in the category (size of wallet) and the
part made with you (share of wallet), following Glady & Croux (2009), "Predicting Customer Wallet
Without Survey Data", Journal of Service Research 11(3). It differs from the paper in three ways:

* The average share has to be supplied. Purchase data only show size times share, so the level of
  the share is at best weakly identified.
* Purchases elsewhere are predicted from everything the model knows about a customer, including
  the share. The paper only uses the size and the fact that it is at least what you observed.
* Customers may differ beyond the covariates (negative binomial instead of Poisson counts), and
  you decide whether that difference says something about their size or their share.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Literal

try:
    import numpy as np
    from numpy.typing import NDArray
    from scipy.optimize import minimize, minimize_scalar
    from scipy.special import digamma, expit, gammaln, logit
except ImportError as e:  # pragma: no cover
    raise ImportError(
        'custlytics.wallet needs numpy and scipy: pip install "custlytics[wallet]"'
    ) from e

import narwhals as nw
from narwhals.typing import IntoDataFrameT

from custlytics._utils import to_frame

Array = NDArray[np.float64]

_SHARE_GRID = np.array([0.01, 0.02, *(i / 20 for i in range(1, 20)), 0.98, 0.99])
_MAX_LOG_K = 12.0  # beyond this the negative binomial is indistinguishable from the Poisson
_CHI2_95 = 3.841458820694124


def _numeric(frame: nw.DataFrame[Any], col: str) -> Array:
    dtype = frame[col].dtype
    if not (dtype.is_numeric() or dtype == nw.Boolean):
        raise TypeError(f"Column {col!r} must be numeric or boolean, got {dtype}; encode it first")
    values = np.asarray(frame[col].cast(nw.Float64).to_numpy(), dtype=np.float64)
    bad = int(np.sum(~np.isfinite(values)))
    if bad:
        raise ValueError(f"Column {col!r} has {bad} missing or infinite values; fill or drop them")
    return values


def _counts(frame: nw.DataFrame[Any], col: str) -> Array:
    x = _numeric(frame, col)
    if np.any(x < 0) or np.any(x != np.round(x)):
        raise ValueError(
            f"Column {col!r} must hold counts (0, 1, 2, ...). For amounts, divide by a typical "
            "transaction and round"
        )
    return x


@dataclass
class _Fit:
    """Parameters on standardized covariates, plus the implied size rate and share."""

    size: Array  # intercept and slopes
    share: Array  # intercept and slopes
    k: float  # 1 / variance of the customer effect; large = Poisson
    loglik: float


def _rates(size: Array, share: Array, V: Array, W: Array) -> tuple[Array, Array]:
    lam = np.exp(np.clip(size[0] + V @ size[1:], -30, 30))
    return np.asarray(lam), np.asarray(expit(share[0] + W @ share[1:]))


def _share_intercept(lam: Array, slope_part: Array, average: float) -> float:
    """Intercept for which the purchase-weighted average share equals ``average``."""
    weight = lam / lam.sum()
    low, high = logit(average) - slope_part.max(), logit(average) - slope_part.min()
    c = 0.5 * (low + high)
    for _ in range(200):
        p = expit(c + slope_part)
        gap = float(weight @ p) - average
        low, high = (low, c) if gap > 0 else (c, high)
        slope = float(weight @ (p * (1 - p)))
        step = c - gap / slope if slope > 0 else low - 1
        new = step if low < step < high else 0.5 * (low + high)
        if abs(new - c) < 1e-13 * (1 + abs(c)):
            break
        c = new
    return float(c)


def _negative_loglik(x: Array, m: Array, k: float) -> float:
    ll = gammaln(x + k) - gammaln(k) - gammaln(x + 1)
    ll += x * np.log(m) - (x + k) * np.log1p(m / k) - x * np.log(k)
    return -float(np.sum(ll))


def _fit_given_share(
    x: Array, V: Array, W: Array, average: float, start: _Fit | None = None
) -> _Fit:
    """Maximum likelihood with the average share held fixed."""
    n_v, n_w, n = V.shape[1], W.shape[1], len(x)

    def unpack(theta: Array) -> tuple[Array, Array, float, Array, Array]:
        size = theta[: n_v + 1]
        slopes = theta[n_v + 1 : n_v + 1 + n_w]
        k = float(np.exp(theta[-1]))
        lam = np.exp(np.clip(size[0] + V @ size[1:], -30, 30))
        share = np.concatenate([[_share_intercept(lam, W @ slopes, average)], slopes])
        return size, share, k, lam, np.asarray(expit(share[0] + W @ slopes))

    def objective(theta: Array) -> tuple[float, Array]:
        _, _, k, lam, p = unpack(theta)
        m = lam * p
        # Derivative of the negative log-likelihood with respect to log(m).
        r = k * (m - x) / (k + m)
        # The share intercept moves with the other parameters to keep the average share fixed.
        curvature = lam * p * (1 - p)
        through = float(r @ (1 - p)) / curvature.sum()
        d_size = r - through * lam * (p - average)
        d_share = r * (1 - p) - through * curvature
        d_k = digamma(x + k) - digamma(k) - np.log1p(m / k) + 1 - (x + k) / (k + m)
        ends = np.array([d_size.sum()]), np.array([-k * d_k.sum()])
        gradient = [ends[0], V.T @ d_size, W.T @ d_share, ends[1]]
        return _negative_loglik(x, m, k) / n, np.concatenate(gradient) / n

    theta = np.zeros(2 + n_v + n_w)
    theta[0] = np.log(x.mean() / average)
    if start is not None:
        theta[1 : n_v + 1], theta[n_v + 1 : n_v + 1 + n_w] = start.size[1:], start.share[1:]
        theta[0] = start.size[0]
        theta[-1] = np.log(start.k)
    bounds = [(-25.0, 25.0)] * (1 + n_v + n_w) + [(-5.0, _MAX_LOG_K)]
    res = minimize(
        objective,
        theta,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 2000, "ftol": 1e-13, "gtol": 1e-7},
    )
    size, share, k, _, _ = unpack(res.x)
    return _Fit(size, share, k, -float(res.fun) * n)


@dataclass
class WalletModel:
    """Size, share and potential of each customer's wallet.

    Parameters
    ----------
    average_share:
        Share of your customers' total purchases in the category that they make with you, between
        0 and 1, for example from market research or a small survey. Market share is a lower
        bound, because it also counts people who never buy from you. It sets the level of all
        predictions: too low a value inflates wallets a lot and the ranking of customers only a
        little. Too high a value distorts the ranking more.

        ``"estimate"`` infers it from the data as in the paper. This relies entirely on the
        assumed functional form and gives a warning with the range of shares that fit the data
        about equally well.
    unexplained:
        What it means if a customer buys more or less from you than similar customers. Purchase
        data cannot tell, and the answer changes who has the most potential:

        * ``"size"`` (default, as in the paper): the wallet is larger, so they buy more elsewhere
          too. Natural if customers differ mostly in need.
        * ``"share"``: they give you a larger part, so less is left elsewhere. Natural if the size
          covariates describe the need well.
        * ``"ignore"``: nothing. Potential depends on the covariates only.

        Customers who rank high under more than one setting are the safest targets.
    """

    average_share: float | Literal["estimate"]
    unexplained: Literal["size", "share", "ignore"] = "size"
    average_share_: float | None = field(default=None, init=False)
    share_interval_: tuple[float, float] | None = field(default=None, init=False)
    size_coef_: dict[str, float] | None = field(default=None, init=False)
    share_coef_: dict[str, float] | None = field(default=None, init=False)
    heterogeneity_: float | None = field(default=None, init=False)
    log_likelihood_: float | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if self.unexplained not in ("size", "share", "ignore"):
            raise ValueError(
                f"unexplained must be 'size', 'share' or 'ignore', got {self.unexplained!r}"
            )
        s = self.average_share
        if s == "estimate":
            return
        if isinstance(s, str) or not 0 < s < 1:
            raise ValueError(f"average_share must be between 0 and 1 or 'estimate', got {s!r}")

    def fit(
        self,
        data: Any,
        transactions_col: str,
        size_covariates: list[str],
        share_covariates: list[str],
    ) -> WalletModel:
        """Fit on one row per customer.

        Parameters
        ----------
        transactions_col:
            Number of purchases with you in a fixed period, the same for everybody. Include
            customers who bought nothing. For amounts, divide by a typical transaction and round.
        size_covariates:
            Columns related to how much the customer buys in total: income, household size,
            company size, region, ...
        share_covariates:
            Columns related to loyalty rather than wealth: tenure, recency, distance to a
            competitor, ... Past purchases reflect both size and share; using them for only one
            of the two attributes the whole difference to it.

        Measure covariates before the period in which purchases are counted.
        """
        if not size_covariates or not share_covariates:
            raise ValueError("Need at least one size covariate and one share covariate")
        frame = to_frame(data, [transactions_col, *size_covariates, *share_covariates])
        x = _counts(frame, transactions_col)
        if x.sum() == 0:
            raise ValueError("No transactions in the data")
        self._columns = (transactions_col, list(size_covariates), list(share_covariates))
        V, self._v = _standardize(self._matrix(frame, size_covariates))
        W, self._w = _standardize(self._matrix(frame, share_covariates))

        if self.average_share == "estimate":
            fit, average = self._estimate_share(x, V, W)
        else:
            average = float(self.average_share)
            fit = _fit_given_share(x, V, W, average)
            self.share_interval_ = None
        self._fit = fit
        self.average_share_ = average
        self.size_coef_ = _original_scale(fit.size, self._v, size_covariates)
        self.share_coef_ = _original_scale(fit.share, self._w, share_covariates)
        poisson = np.log(fit.k) > _MAX_LOG_K - 0.01
        self.heterogeneity_ = 0.0 if poisson else 1 / fit.k
        self.log_likelihood_ = fit.loglik
        return self

    def _estimate_share(self, x: Array, V: Array, W: Array) -> tuple[_Fit, float]:
        fits: list[_Fit] = []
        for s in _SHARE_GRID:
            start = fits[-1] if fits else None
            a = _fit_given_share(x, V, W, float(s), start)
            b = _fit_given_share(x, V, W, float(s))
            fits.append(a if a.loglik > b.loglik else b)
        logliks = np.array([f.loglik for f in fits])
        i = int(logliks.argmax())
        low, high = _SHARE_GRID[max(i - 1, 0)], _SHARE_GRID[min(i + 1, len(fits) - 1)]
        res = minimize_scalar(
            lambda s: -_fit_given_share(x, V, W, float(s), fits[i]).loglik,
            bounds=(low, high),
            method="bounded",
        )
        best, average = fits[i], float(_SHARE_GRID[i])
        if -res.fun > best.loglik:
            average = float(res.x)
            best = _fit_given_share(x, V, W, average, fits[i])
        plausible = _SHARE_GRID[2 * (best.loglik - logliks) <= _CHI2_95]
        self.share_interval_ = (
            float(min(plausible.min(initial=1.0), average)),
            float(max(plausible.max(initial=0.0), average)),
        )
        warnings.warn(
            f"Estimated an average share of {average:.0%}, but average shares from "
            f"{self.share_interval_[0]:.0%} to {self.share_interval_[1]:.0%} fit the data about "
            "equally well, and even this range assumes that the functional form is right. Use the "
            "ranking of customers rather than the amounts, or supply average_share.",
            stacklevel=3,
        )
        return best, average

    def predict(self, data: IntoDataFrameT) -> IntoDataFrameT:
        """Add wallet predictions to a frame with the columns used in :meth:`fit`.

        * ``wallet_potential``: expected purchases made elsewhere, the room for growth
        * ``wallet_size``: observed purchases plus ``wallet_potential``
        * ``wallet_share``: expected share of purchases made with you
        """
        if self.average_share_ is None:
            raise RuntimeError("Model is not fitted yet. Call fit() first.")
        transactions_col, size_covariates, share_covariates = self._columns
        frame = to_frame(data, [transactions_col, *size_covariates, *share_covariates])
        x = _counts(frame, transactions_col)
        lam, p = self._predict_rates(frame)
        # Given a customer's own purchase rate, purchases elsewhere are independent of x. So x only
        # matters through what it says about that rate compared with similar customers.
        own = (self._fit.k + x) / (self._fit.k + lam * p)
        if self.unexplained == "size":
            lam = lam * own
        elif self.unexplained == "share":
            p = np.minimum(p * own, 1.0)
        potential = lam * (1 - p)
        native = nw.get_native_namespace(frame)
        new = {"wallet_size": x + potential, "wallet_share": p, "wallet_potential": potential}
        return frame.with_columns(  # type: ignore[no-any-return]
            *(nw.new_series(name, v, nw.Float64, backend=native) for name, v in new.items())
        ).to_native()

    def goodness_of_fit(
        self, data: Any, n_simulations: int = 200, seed: int = 0
    ) -> dict[str, float]:
        """Parametric bootstrap test of the assumed distribution, on the data used in ``fit``.

        Returns ``dispersion``, the mean squared standardized residual (about 1 if the model
        fits), and ``p_value``. A small p-value means the purchase counts do not look like the
        model. A large one does not confirm the split into size and share, which purchase data
        cannot reveal.
        """
        if self.average_share_ is None:
            raise RuntimeError("Model is not fitted yet. Call fit() first.")
        if n_simulations < 1:
            raise ValueError("n_simulations must be >= 1")
        transactions_col, size_covariates, share_covariates = self._columns
        frame = to_frame(data, [transactions_col, *size_covariates, *share_covariates])
        x = _counts(frame, transactions_col)
        V = self._scaled(frame, size_covariates, self._v)
        W = self._scaled(frame, share_covariates, self._w)
        lam, p = _rates(self._fit.size, self._fit.share, V, W)
        k, mean = self._fit.k, lam * p
        observed = _pearson(x, mean, k)
        rng = np.random.default_rng(seed)
        larger = 0
        for _ in range(n_simulations):
            own = rng.gamma(k, 1 / k, len(x))
            simulated = rng.poisson(mean * own).astype(np.float64)
            if simulated.sum() == 0:
                continue
            refit = _fit_given_share(simulated, V, W, self.average_share_, self._fit)
            lam_s, p_s = _rates(refit.size, refit.share, V, W)
            larger += _pearson(simulated, lam_s * p_s, refit.k) >= observed
        return {"dispersion": observed, "p_value": (larger + 1) / (n_simulations + 1)}

    def _predict_rates(self, frame: nw.DataFrame[Any]) -> tuple[Array, Array]:
        _, size_covariates, share_covariates = self._columns
        V = self._scaled(frame, size_covariates, self._v)
        W = self._scaled(frame, share_covariates, self._w)
        return _rates(self._fit.size, self._fit.share, V, W)

    def _scaled(
        self, frame: nw.DataFrame[Any], cols: list[str], scaling: tuple[Array, Array]
    ) -> Array:
        return np.asarray((self._matrix(frame, cols) - scaling[0]) / scaling[1])

    @staticmethod
    def _matrix(frame: nw.DataFrame[Any], cols: list[str]) -> Array:
        return np.column_stack([_numeric(frame, c) for c in cols])


def _standardize(X: Array) -> tuple[Array, tuple[Array, Array]]:
    mean, scale = X.mean(axis=0), X.std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    return (X - mean) / scale, (mean, scale)


def _original_scale(
    coef: Array, scaling: tuple[Array, Array], names: list[str]
) -> dict[str, float]:
    slopes = coef[1:] / scaling[1]
    intercept = float(coef[0] - slopes @ scaling[0])
    return {"intercept": intercept, **{n: float(c) for n, c in zip(names, slopes, strict=True)}}


def _pearson(x: Array, mean: Array, k: float) -> float:
    return float(np.mean((x - mean) ** 2 / (mean * (1 + mean / k))))
