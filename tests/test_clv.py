"""CLV models, validated against lifetimes 0.11 on the CDNOW dataset."""

from pathlib import Path

import narwhals as nw
import numpy as np
import pytest

pytest.importorskip("scipy")

import custlytics as cl
from custlytics.clv import BetaGeoFitter, GammaGammaFitter, ParetoNBDFitter, predict_clv

CDNOW = Path(__file__).parent / "data" / "cdnow_summary.csv"

# Reference values produced by lifetimes 0.11.3 on the same data (weekly units).
BGF_PARAMS = {"r": 0.242593, "alpha": 4.413532, "a": 0.792886, "b": 2.425752}
GGF_PARAMS = {"p": 6.248802, "q": 3.744588, "v": 15.447748}
EXP_39 = [1.225910, 0.203251, 0.194781]
P_ALIVE = [0.726609, 0.212227, 1.0]
UNCOND = [0.053185, 0.431761, 1.195016]
AVG_VALUE = [24.658616, 18.911480, 35.171002]
CLV_12M = [36.278496, 4.637466, 8.344093]


@pytest.fixture(scope="module")
def cdnow():  # type: ignore[no-untyped-def]
    import polars as pl

    return pl.read_csv(CDNOW).rename(
        {"ID": "customer_id", "x": "frequency", "t_x": "recency", "zbar": "monetary_value"}
    )


@pytest.fixture(scope="module")
def bgf(cdnow) -> BetaGeoFitter:  # type: ignore[no-untyped-def]
    return BetaGeoFitter().fit(cdnow)


@pytest.fixture(scope="module")
def ggf(cdnow) -> GammaGammaFitter:  # type: ignore[no-untyped-def]
    return GammaGammaFitter().fit(cdnow)


def head3(cdnow):  # type: ignore[no-untyped-def]
    h = cdnow.head(3)
    return h["frequency"], h["recency"], h["T"], h["monetary_value"]


def test_bgf_params_match_lifetimes(bgf: BetaGeoFitter) -> None:
    assert bgf.params_ is not None
    for k, v in BGF_PARAMS.items():
        assert bgf.params_[k] == pytest.approx(v, rel=1e-3), k


def test_bgf_predictions_match_lifetimes(bgf: BetaGeoFitter, cdnow) -> None:  # type: ignore[no-untyped-def]
    x, t_x, T, _ = head3(cdnow)
    np.testing.assert_allclose(
        bgf.conditional_expected_number_of_purchases_up_to_time(39, x, t_x, T), EXP_39, rtol=1e-3
    )
    np.testing.assert_allclose(bgf.conditional_probability_alive(x, t_x, T), P_ALIVE, rtol=1e-3)
    np.testing.assert_allclose(
        bgf.expected_number_of_purchases_up_to_time([1, 10, 39]), UNCOND, rtol=1e-3
    )


def test_ggf_matches_lifetimes(bgf: BetaGeoFitter, ggf: GammaGammaFitter, cdnow) -> None:  # type: ignore[no-untyped-def]
    assert ggf.params_ is not None
    for k, v in GGF_PARAMS.items():
        assert ggf.params_[k] == pytest.approx(v, rel=1e-3), k
    x, t_x, T, m = head3(cdnow)
    np.testing.assert_allclose(ggf.conditional_expected_average_profit(x, m), AVG_VALUE, rtol=1e-3)
    clv = ggf.customer_lifetime_value(bgf, x, t_x, T, m, time=12, discount_rate=0.01, freq="W")
    np.testing.assert_allclose(clv, CLV_12M, rtol=1e-3)


def test_array_inputs_equal_frame_inputs(cdnow) -> None:  # type: ignore[no-untyped-def]
    arr = BetaGeoFitter().fit(frequency=cdnow["frequency"], recency=cdnow["recency"], T=cdnow["T"])
    assert arr.params_ == pytest.approx(BetaGeoFitter().fit(cdnow).params_)


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_end_to_end_from_transactions(backend: str) -> None:
    tx = cl.generate_transactions(n_customers=800, backend=backend)
    summary = cl.summary_data_from_transaction_data(tx, "customer_id", "date", "amount", freq="W")
    bgf = BetaGeoFitter().fit(summary)
    ggf = GammaGammaFitter().fit(summary)
    out = predict_clv(summary, bgf, ggf, time=12, freq="W")
    assert type(out) is type(summary)

    frame = nw.from_native(out)
    assert {"p_alive", "expected_purchases", "expected_avg_value", "clv"} <= set(frame.columns)
    assert frame["p_alive"].min() >= 0 and frame["p_alive"].max() <= 1
    assert frame["expected_purchases"].min() >= 0
    assert frame["clv"].min() >= 0
    # Customers seen as more likely alive should, on average, be worth more.
    hi = frame.filter(nw.col("p_alive") > 0.8)["clv"].mean()
    lo = frame.filter(nw.col("p_alive") < 0.2)["clv"].mean()
    assert hi > lo


def test_predict_without_value_model(bgf: BetaGeoFitter, cdnow) -> None:  # type: ignore[no-untyped-def]
    out = predict_clv(cdnow, bgf, freq="W")
    assert "clv" not in out.columns and "p_alive" in out.columns


def test_errors(cdnow) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(RuntimeError, match="not fitted"):
        BetaGeoFitter().conditional_probability_alive([1], [1], [2])
    with pytest.raises(RuntimeError, match="not fitted"):
        GammaGammaFitter().conditional_expected_average_profit([1], [10])
    with pytest.raises(ValueError, match="recency"):
        BetaGeoFitter().fit(frequency=[1], recency=[5], T=[2])
    with pytest.raises(ValueError, match="summary frame"):
        BetaGeoFitter().fit(frequency=[1])
    with pytest.raises(ValueError, match="summary frame"):
        GammaGammaFitter().fit(frequency=[1])
    with pytest.raises(ValueError, match="monetary_value"):
        GammaGammaFitter().fit(frequency=[1, 2], monetary_value=[10, 0])
    with pytest.raises(KeyError, match="frequency"):
        BetaGeoFitter().fit(cdnow.drop("frequency"))
    with pytest.raises(ValueError, match="freq"):
        predict_clv(cdnow, BetaGeoFitter().fit(cdnow), freq="Y")


@pytest.mark.parametrize("model", [BetaGeoFitter, ParetoNBDFitter])
def test_freq_is_required(cdnow, model) -> None:  # type: ignore[no-untyped-def]
    """Weekly summaries used to be read as daily without notice, inflating CLV 5-7x."""
    m, ggf = model().fit(cdnow), GammaGammaFitter().fit(cdnow)
    with pytest.raises(ValueError, match="freq is required"):
        predict_clv(cdnow, m, ggf)
    x, t_x, T, mv = head3(cdnow)
    with pytest.raises(ValueError, match="freq is required"):
        ggf.customer_lifetime_value(m, x, t_x, T, mv)


@pytest.mark.parametrize("model", [BetaGeoFitter, ParetoNBDFitter])
def test_daily_and_weekly_clv_agree(model) -> None:  # type: ignore[no-untyped-def]
    tx = cl.generate_transactions(n_customers=800, backend="polars")
    total = {}
    for freq in ("D", "W"):
        s = cl.summary_data_from_transaction_data(tx, "customer_id", "date", "amount", freq=freq)
        out = predict_clv(s, model().fit(s), GammaGammaFitter().fit(s), freq=freq)
        total[freq] = out["clv"].sum()
    assert total["D"] == pytest.approx(total["W"], rel=0.03)  # 30 days vs 4.345 weeks a month


def test_pareto_nbd_matches_published_cdnow_fit(cdnow) -> None:  # type: ignore[no-untyped-def]
    """Estimates from Fader, Hardie & Lee (2005), Table 2."""
    m = ParetoNBDFitter().fit(cdnow)
    assert m.params_ == pytest.approx(
        {"r": 0.5533, "alpha": 10.5776, "s": 0.6061, "beta": 11.6663}, rel=1e-3
    )
    assert m.log_likelihood_ is not None
    assert m.log_likelihood_ * len(cdnow) == pytest.approx(-9594.98, abs=0.01)


def test_pareto_nbd_predictions_match_lifetimes(cdnow) -> None:  # type: ignore[no-untyped-def]
    m = ParetoNBDFitter(params_={"r": 0.5533, "alpha": 10.5776, "s": 0.6061, "beta": 11.6663})
    x, t_x, T, _ = head3(cdnow)
    np.testing.assert_allclose(
        m.conditional_probability_alive(x, t_x, T), [0.869137, 0.167893, 0.295128], rtol=1e-5
    )
    np.testing.assert_allclose(m.predict(39, x, t_x, T), [1.455200, 0.171010, 0.107079], rtol=1e-5)
    np.testing.assert_allclose(
        m.expected_number_of_purchases_up_to_time([1, 10, 39]),
        [0.051009, 0.427820, 1.213522],
        rtol=1e-5,
    )


@pytest.mark.parametrize("alpha,s,beta", [(10.0, 0.6, 12.0), (70.0, 1.3, 4.0), (5.0, 1.0, 5.0)])
@pytest.mark.parametrize("x,t_x,T", [(0, 0, 39), (2, 30, 39), (300, 360, 370)])
def test_pareto_nbd_integral(alpha, s, beta, x, t_x, T) -> None:  # type: ignore[no-untyped-def]
    """The closed form equals numerical integration, also for very frequent buyers."""
    from scipy.integrate import quad

    r = 0.8
    scale = (r + x) * np.log(alpha + t_x)

    def f(u: float) -> float:
        return float(np.exp(scale - (r + x) * np.log(alpha + u) - (s + 1) * np.log(beta + u)))

    expected = np.log(s * quad(f, t_x, T, epsabs=0, epsrel=1e-10, limit=300)[0]) - scale
    got = ParetoNBDFitter._log_dropout_integral(
        np.array([r, alpha, s, beta]), np.array([float(x)]), np.array([float(t_x)]), np.array([T])
    )
    assert got[0] == pytest.approx(expected, abs=1e-7)


def test_pareto_nbd_continuous_at_s_equal_one() -> None:
    def expected(s: float) -> float:
        m = ParetoNBDFitter(params_={"r": 1.0, "alpha": 5.0, "s": s, "beta": 5.0})
        return float(m.predict(10, 2, 8, 12))

    assert expected(1.0) == pytest.approx(expected(1.0 + 1e-6), rel=1e-5)
