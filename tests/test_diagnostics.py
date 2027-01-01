from datetime import datetime

import narwhals as nw
import numpy as np
import pytest
from conftest import rows

import custlytics as cl
from custlytics.clv import BetaGeoFitter, GammaGammaFitter, ParetoNBDFitter
from custlytics.diagnostics import evaluate_holdout, holdout_by_frequency


def test_split_by_hand(tx) -> None:  # type: ignore[no-untyped-def]
    out = cl.calibration_and_holdout_data(
        tx, "customer_id", "date", datetime(2025, 1, 31), "amount"
    )
    assert type(out) is type(tx)
    got = rows(out)
    assert set(got) == {"A", "B", "C"}  # D is first seen in the holdout
    a = got["A"]
    assert (a["frequency_cal"], a["recency_cal"], a["T_cal"]) == (2, 30.0, 30.0)
    assert (a["monetary_value_cal"], a["monetary_value_holdout"]) == (25.0, 5.0)
    assert (a["frequency_holdout"], a["duration_holdout"]) == (1, 48.0)  # to 2025-03-20
    assert (got["B"]["frequency_holdout"], got["B"]["monetary_value_holdout"]) == (0, 0.0)


def test_split_boundaries(backend: str) -> None:
    dates = [
        datetime(2025, 1, 1),
        datetime(2025, 1, 10, 22),
        datetime(2025, 1, 11),
        datetime(2025, 1, 20, 9),
    ]
    data = {"customer_id": ["A"] * 4, "date": dates}
    tx = nw.from_dict(data, backend=backend).to_native()
    args = (tx, "customer_id", "date", datetime(2025, 1, 10))
    # Both end days are inclusive, and no purchase lands in both periods.
    a = rows(cl.calibration_and_holdout_data(*args, observation_period_end=datetime(2025, 1, 20)))[
        "A"
    ]
    assert (a["frequency_cal"], a["frequency_holdout"], a["duration_holdout"]) == (1, 2, 10.0)
    assert rows(cl.calibration_and_holdout_data(*args, freq="W"))["A"]["duration_holdout"] == 10 / 7


def test_split_errors(tx) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError, match="before the end"):
        cl.calibration_and_holdout_data(tx, "customer_id", "date", datetime(2025, 3, 20))
    with pytest.raises(ValueError, match="No transactions"):
        cl.calibration_and_holdout_data(tx, "customer_id", "date", datetime(2024, 1, 1))


@pytest.mark.parametrize("model", [BetaGeoFitter, ParetoNBDFitter])
def test_evaluate_holdout(backend: str, model) -> None:  # type: ignore[no-untyped-def]
    tx = cl.generate_transactions(n_customers=1500, backend=backend)
    split = cl.calibration_and_holdout_data(
        tx, "customer_id", "date", datetime(2025, 9, 30), "amount", freq="W"
    )
    fitted = model().fit(split)
    assert GammaGammaFitter().fit(split).params_ is not None
    m = evaluate_holdout(split, fitted)
    frame = nw.from_native(split)
    assert m["n_customers"] == len(frame)
    assert m["actual_purchases"] == frame["frequency_holdout"].sum()
    assert m["rmse"] < m["rmse_naive"]
    assert m["mae"] < m["mae_naive"]

    native = holdout_by_frequency(split, fitted, max_frequency=4)
    assert type(native) is type(split)
    table = nw.from_native(native)
    assert table["frequency_cal"].to_list() == [0, 1, 2, 3, 4]
    assert table["n_customers"].sum() == len(frame)
    weighted = np.dot(table["n_customers"].to_numpy(), table["predicted"].to_numpy())
    assert weighted == pytest.approx(m["predicted_purchases"])


def test_diagnostics_errors(tx) -> None:  # type: ignore[no-untyped-def]
    split = cl.calibration_and_holdout_data(tx, "customer_id", "date", datetime(2025, 1, 31))
    with pytest.raises(KeyError, match="frequency_cal"):
        evaluate_holdout(tx, BetaGeoFitter())
    with pytest.raises(ValueError, match="max_frequency"):
        holdout_by_frequency(split, BetaGeoFitter(), max_frequency=0)
