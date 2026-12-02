"""CLV models, validated against lifetimes 0.11 on the CDNOW dataset."""

from pathlib import Path

import narwhals as nw
import numpy as np
import pytest

pytest.importorskip("scipy")

import custlytics as cl
from custlytics.clv import BetaGeoFitter, GammaGammaFitter, predict_clv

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
