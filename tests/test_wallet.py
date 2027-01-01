import warnings

import narwhals as nw
import numpy as np
import pytest
from scipy.optimize import approx_fprime
from scipy.stats import nbinom, spearmanr

import custlytics as cl
from custlytics.wallet import WalletModel, _fit_given_share, _negative_loglik, _rates

COLS = ("transactions", ["income"], ["tenure"])


@pytest.fixture(scope="module")
def customers():  # type: ignore[no-untyped-def]
    return cl.generate_wallets(backend="polars")


def true_average(data) -> float:  # type: ignore[no-untyped-def]
    f = nw.from_native(data)
    return float(f["transactions"].sum() / f["true_size"].sum())


def rank_quality(data, prediction) -> float:  # type: ignore[no-untyped-def]
    elsewhere = nw.from_native(data)["true_size"] - nw.from_native(data)["transactions"]
    return float(spearmanr(prediction, elsewhere.to_numpy())[0])


def test_recovers_the_truth(backend: str) -> None:
    data = cl.generate_wallets(backend=backend)
    share = true_average(data)
    model = WalletModel(average_share=share).fit(data, *COLS)
    assert model.size_coef_ is not None and model.share_coef_ is not None
    assert model.size_coef_["income"] == pytest.approx(0.03, abs=0.004)
    assert model.size_coef_["intercept"] == pytest.approx(np.log(15) - 1.5, abs=0.25)
    assert model.share_coef_["tenure"] == pytest.approx(0.25, abs=0.03)
    assert model.heterogeneity_ == pytest.approx(1 / 3, abs=0.04)

    out = model.predict(data)
    assert type(out) is type(data)
    f = nw.from_native(out)
    potential = f["wallet_potential"].to_numpy()
    size, bought = f["wallet_size"].to_numpy(), f["transactions"].to_numpy()
    np.testing.assert_allclose(size, bought + potential)
    assert size.sum() == pytest.approx(f["true_size"].sum(), rel=0.02)
    assert np.corrcoef(f["wallet_share"].to_numpy(), f["true_share"].to_numpy())[0, 1] > 0.99
    assert rank_quality(data, potential) > rank_quality(data, bought) + 0.2


def test_average_share_is_honoured(customers) -> None:  # type: ignore[no-untyped-def]
    """The supplied level affects the amounts far more than the ranking."""
    out = {}
    for share in (0.2, 0.4):
        f = WalletModel(share, unexplained="ignore").fit(customers, *COLS).predict(customers)
        rate = f["wallet_potential"] / (1 - f["wallet_share"])
        assert (rate * f["wallet_share"]).sum() / rate.sum() == pytest.approx(share)
        out[share] = f["wallet_potential"].to_numpy()
    assert out[0.2].sum() > 2 * out[0.4].sum()
    assert spearmanr(out[0.2], out[0.4])[0] > 0.9


def test_likelihood_and_gradient() -> None:
    rng = np.random.default_rng(0)
    x, mean = rng.poisson(4, 50).astype(float), rng.uniform(1, 8, 50)
    k = 1.7
    assert _negative_loglik(x, mean, k) == pytest.approx(-nbinom.logpmf(x, k, k / (k + mean)).sum())
    # At the optimum, no small change of the free parameters improves the likelihood.
    V, W = rng.normal(size=(400, 2)), rng.normal(size=(400, 1))
    lam, p = _rates(np.array([2.0, 0.4, -0.2]), np.array([0.3, 0.8]), V, W)
    y = rng.poisson(lam * p * rng.gamma(2, 0.5, 400)).astype(float)
    share = float((lam * p).sum() / lam.sum())
    fit = _fit_given_share(y, V, W, share)

    def value(theta):  # type: ignore[no-untyped-def]
        from custlytics.wallet import _share_intercept

        rate = np.exp(theta[0] + V @ theta[1:3])
        level = _share_intercept(rate, W @ theta[3:4], share)
        _, q = _rates(theta[:3], np.array([level, theta[3]]), V, W)
        return _negative_loglik(y, rate * q, float(np.exp(theta[4])))

    best = np.array([*fit.size, fit.share[1], np.log(fit.k)])
    assert value(best) == pytest.approx(-fit.loglik)
    np.testing.assert_allclose(approx_fprime(best, value, 1e-6), 0, atol=0.02)


def test_unexplained_differences() -> None:
    """Two similar customers, one buys far more: each setting reads that differently."""
    data = cl.generate_wallets(n_customers=2000, backend="polars")
    share = true_average(data)
    pair = data.head(2).with_columns(income=50.0, tenure=5.0).drop("transactions")
    pair = nw.from_native(pair).with_columns(
        nw.new_series("transactions", [1, 30], nw.Int64, backend="polars")
    )
    got = {}
    for how in ("size", "share", "ignore"):
        model = WalletModel(share, unexplained=how).fit(data, *COLS)  # type: ignore[arg-type]
        got[how] = model.predict(pair.to_native())
    low, high = got["size"]["wallet_potential"]
    assert high > 2 * low
    low, high = got["share"]["wallet_potential"]
    assert high < low
    assert got["share"]["wallet_share"].max() <= 1
    low, high = got["ignore"]["wallet_potential"]
    assert high == low


def test_estimated_share_comes_with_a_warning() -> None:
    data = cl.generate_wallets(n_customers=3000, backend="polars")
    with pytest.warns(UserWarning, match="fit the data about equally well"):
        model = WalletModel("estimate").fit(data, *COLS)
    assert model.average_share_ is not None and model.share_interval_ is not None
    low, high = model.share_interval_
    assert low <= model.average_share_ <= high
    assert low - 0.05 <= true_average(data) <= high + 0.05
    # Supplying the estimate gives the same fit without a warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        again = WalletModel(model.average_share_).fit(data, *COLS)
    assert again.log_likelihood_ == pytest.approx(model.log_likelihood_, abs=0.01)
    assert again.share_interval_ is None


def test_no_overdispersion() -> None:
    rng = np.random.default_rng(1)
    v, w = rng.normal(size=3000), rng.normal(size=3000)
    x = rng.poisson(np.exp(2 + 0.5 * v) / (1 + np.exp(-0.5 * w)))
    data = nw.from_dict({"v": v, "w": w, "x": x}, backend="polars").to_native()
    model = WalletModel(0.5).fit(data, "x", ["v"], ["w"])
    assert model.heterogeneity_ is not None and model.heterogeneity_ < 0.01


def test_goodness_of_fit() -> None:
    data = cl.generate_wallets(n_customers=1500, backend="polars")
    good = WalletModel(0.4).fit(data, *COLS).goodness_of_fit(data, n_simulations=50)
    assert good["p_value"] > 0.05 and good["dispersion"] == pytest.approx(1, abs=0.15)
    # A few customers far outside the assumed distribution are noticed.
    odd = nw.from_native(data).with_row_index("row")
    odd = odd.with_columns(
        nw.when(nw.col("row") % 100 == 0)
        .then(400)
        .otherwise(nw.col("transactions"))
        .alias("transactions")
    ).to_native()
    bad = WalletModel(0.4).fit(odd, *COLS).goodness_of_fit(odd, n_simulations=50)
    assert bad["p_value"] < 0.05


def test_errors(customers) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(TypeError, match="average_share"):
        WalletModel()  # type: ignore[call-arg]
    for share in (0, 1, 20, "auto"):
        with pytest.raises(ValueError, match="average_share"):
            WalletModel(share)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unexplained"):
        WalletModel(0.2, unexplained="both")  # type: ignore[arg-type]
    model = WalletModel(0.2)
    with pytest.raises(RuntimeError, match="not fitted"):
        model.predict(customers)
    with pytest.raises(RuntimeError, match="not fitted"):
        model.goodness_of_fit(customers)
    with pytest.raises(ValueError, match="at least one"):
        model.fit(customers, "transactions", ["income"], [])
    with pytest.raises(ValueError, match="counts"):
        model.fit(customers, "true_share", ["income"], ["tenure"])
    with pytest.raises(TypeError, match="numeric"):
        model.fit(customers, "transactions", ["customer_id"], ["tenure"])
    empty = customers.with_columns(transactions=0)
    with pytest.raises(ValueError, match="No transactions"):
        model.fit(empty, *COLS)
    gap = customers.with_columns(income=nw.to_native(nw.from_native(customers)["income"]).shift(1))
    with pytest.raises(ValueError, match="missing"):
        model.fit(gap, *COLS)
    with pytest.raises(ValueError, match="n_simulations"):
        model.fit(customers, *COLS).goodness_of_fit(customers, n_simulations=0)
