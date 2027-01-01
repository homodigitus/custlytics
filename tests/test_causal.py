from datetime import datetime

import narwhals as nw
import numpy as np
import pytest
from conftest import rows

import custlytics as cl
from custlytics.causal import (
    UpliftModel,
    campaign_effect,
    covariate_balance,
    uplift_by_group,
    uplift_curve,
)

COVARIATES = ["recency", "frequency"]


def simulate(backend: str = "polars", **kwargs):  # type: ignore[no-untyped-def]
    native = cl.generate_campaign(backend=backend, **kwargs)  # type: ignore[arg-type]
    return native, nw.from_native(native)


def covers(result: dict[str, float], truth: float) -> bool:
    return result["ci_lower"] <= truth <= result["ci_upper"]


# ------------------------------------------------------------------ campaign_data


def campaign(backend: str, ids: str = "ABCDE"):  # type: ignore[no-untyped-def]
    data = {"customer_id": list(ids), "treated": [1, 0, 1, 0, 1][: len(ids)]}
    return nw.from_dict(data, backend=backend).to_native()


def test_campaign_data_by_hand(tx, backend: str) -> None:  # type: ignore[no-untyped-def]
    args = ("customer_id", "date", "amount", datetime(2025, 1, 31, 15))
    out = cl.campaign_data(campaign(backend), tx, *args, outcome_days=33)
    assert type(out) is type(tx)
    got = rows(out)
    assert set(got) == set("ABCDE")  # nobody is dropped, E never bought at all
    a = got["A"]
    assert (a["recency"], a["tenure"], a["frequency"], a["monetary"]) == (20.0, 30.0, 3, 35.0)
    # The campaign day counts as outcome; 33 days later, 2025-03-05 is just outside.
    assert (a["orders_after"], a["spend_after"], a["purchased_after"]) == (1, 30.0, 1)
    assert (got["B"]["orders_after"], got["B"]["purchased_after"]) == (0, 0)
    assert (got["D"]["frequency"], got["D"]["spend_after"]) == (0, 70.0)
    frame = nw.from_native(out)
    new = frame.filter(nw.col("recency").is_null())["customer_id"].to_list()
    assert new == ["D", "E"]


def test_campaign_data_checks(tx, backend: str) -> None:  # type: ignore[no-untyped-def]
    args = (tx, "customer_id", "date", "amount")
    with pytest.warns(UserWarning, match="may be incomplete"):
        cl.campaign_data(campaign(backend), *args, datetime(2025, 3, 10), outcome_days=30)
    with pytest.raises(ValueError, match="one row per customer"):
        cl.campaign_data(campaign(backend, "AAB"), *args, datetime(2025, 1, 31))
    with pytest.raises(ValueError, match="outcome_days"):
        cl.campaign_data(campaign(backend), *args, datetime(2025, 1, 31), outcome_days=0)


# ------------------------------------------------------------------ campaign_effect


def test_difference_in_means_by_hand(backend: str) -> None:
    data = {"t": [1, 1, 1, 0, 0], "y": [4.0, 6.0, 8.0, 1.0, 3.0]}
    r = campaign_effect(nw.from_dict(data, backend=backend).to_native(), "t", "y", randomized=True)
    assert (r["effect"], r["control_mean"], r["relative_effect"]) == (4.0, 2.0, 2.0)
    assert r["std_error"] == pytest.approx(np.sqrt(4 / 3 + 2 / 2))
    assert (r["n_treated"], r["n_control"]) == (3, 2)


def test_covariates_sharpen_a_randomized_campaign(backend: str) -> None:
    native, f = simulate(backend, n_customers=8000)
    plain = campaign_effect(native, "treated", "spend", randomized=True)
    adjusted = campaign_effect(native, "treated", "spend", COVARIATES, randomized=True)
    truth = f["true_uplift"].mean()
    assert covers(plain, truth) and covers(adjusted, truth)
    assert adjusted["std_error"] < 0.75 * plain["std_error"]


def test_adjustment_removes_targeting_bias() -> None:
    native, f = simulate(n_customers=20_000, randomized=False)
    ate = f["true_uplift"].mean()
    att = f.filter(nw.col("treated") == 1)["true_uplift"].mean()
    naive = campaign_effect(native, "treated", "spend", randomized=True)
    assert naive["effect"] > 2 * ate  # pretending it was randomized is badly wrong
    assert covers(campaign_effect(native, "treated", "spend", COVARIATES, randomized=False), ate)
    on_treated = campaign_effect(
        native, "treated", "spend", COVARIATES, randomized=False, estimand="att"
    )
    assert covers(on_treated, att)
    assert on_treated["effect"] + on_treated["control_mean"] == pytest.approx(
        f.filter(nw.col("treated") == 1)["spend"].mean()
    )


@pytest.mark.parametrize("estimand", ["ate", "att"])
def test_interval_coverage(estimand: str) -> None:
    """About 95% of the intervals contain the truth, in repeated observational campaigns."""
    _, big = simulate(n_customers=100_000, seed=1, randomized=False)
    target = big if estimand == "ate" else big.filter(nw.col("treated") == 1)
    truth = target["true_uplift"].mean()
    hits = []
    for seed in range(100):
        native, _ = simulate(n_customers=600, seed=1000 + seed, randomized=False)
        r = campaign_effect(
            native,
            "treated",
            "spend",
            COVARIATES,
            randomized=False,
            estimand=estimand,  # type: ignore[arg-type]
        )
        hits.append(covers(r, truth))
    assert 0.87 <= np.mean(hits) <= 1.0


def test_backends_agree() -> None:
    results = [
        campaign_effect(simulate(b)[0], "treated", "spend", COVARIATES, randomized=False)
        for b in ("pandas", "polars")
    ]
    assert results[0] == pytest.approx(results[1])


class Constant:
    """Minimal learner with the scikit-learn interface."""

    def fit(self, X, y):  # type: ignore[no-untyped-def]
        self.value = float(np.mean(y))
        return self

    def predict(self, X):  # type: ignore[no-untyped-def]
        return np.full(len(X), self.value)


def test_custom_models_and_double_robustness() -> None:
    """A useless outcome model is fine as long as the propensity model is right."""
    native, f = simulate(n_customers=20_000, randomized=False)
    model = Constant()
    r = campaign_effect(
        native, "treated", "spend", COVARIATES, randomized=False, outcome_model=model
    )
    assert covers(r, f["true_uplift"].mean())
    assert not hasattr(model, "value")  # the caller's model is not modified


def test_overlap_warning_depends_on_the_question() -> None:
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, 1, 2000), rng.normal(12, 1, 2000)])
    d = np.concatenate([rng.integers(0, 2, 2000), np.zeros(2000, dtype=int)])
    y = x + 2 * d + rng.normal(0, 1, 4000)
    data = nw.from_dict({"x": x, "d": d, "y": y}, backend="polars").to_native()
    with pytest.warns(UserWarning, match="comparable"):
        campaign_effect(data, "d", "y", ["x"], randomized=False)
    # Controls unlike any treated customer do not matter for the effect on the treated.
    r = campaign_effect(data, "d", "y", ["x"], randomized=False, estimand="att")
    assert covers(r, 2.0)


def test_rare_binary_outcome() -> None:
    rng = np.random.default_rng(0)
    n = 400
    data = {"x": rng.normal(size=n), "d": np.arange(n) % 2, "y": np.zeros(n)}
    data["y"][:3] = 1  # some training folds have no buyer in one group
    f = nw.from_dict(data, backend="polars").to_native()
    from custlytics.causal import _Logistic

    r = campaign_effect(f, "d", "y", ["x"], randomized=True, outcome_model=_Logistic())
    assert np.isfinite(r["effect"]) and r["std_error"] > 0


def test_effect_errors() -> None:
    native, f = simulate(n_customers=200)
    with pytest.raises(TypeError, match="randomized"):
        campaign_effect(native, "treated", "spend")  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="covariates are required"):
        campaign_effect(native, "treated", "spend", randomized=False)
    with pytest.raises(ValueError, match="estimand"):
        campaign_effect(native, "treated", "spend", randomized=True, estimand="x")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="confidence"):
        campaign_effect(native, "treated", "spend", randomized=True, confidence=95)
    with pytest.raises(ValueError, match="0/1"):
        campaign_effect(native, "frequency", "spend", randomized=True)
    with pytest.raises(TypeError, match="numeric"):
        campaign_effect(native, "treated", "spend", ["customer_id"], randomized=True)
    with pytest.raises(ValueError, match="n_folds"):
        campaign_effect(native, "treated", "spend", COVARIATES, randomized=True, n_folds=1)
    with pytest.raises(ValueError, match="at least 10"):
        campaign_effect(f.head(12).to_native(), "treated", "spend", COVARIATES, randomized=True)
    with pytest.raises(ValueError, match="at least 2"):
        campaign_effect(
            f.filter(nw.col("treated") == 1).to_native(), "treated", "spend", randomized=True
        )
    gap = f.with_columns(nw.when(nw.col("recency") > 5).then(nw.col("recency"))).to_native()
    with pytest.raises(ValueError, match="missing"):
        campaign_effect(gap, "treated", "spend", COVARIATES, randomized=True)


def test_covariate_balance(backend: str) -> None:
    for randomized in (True, False):
        native, _ = simulate(backend, randomized=randomized)
        out = covariate_balance(native, "treated", COVARIATES)
        assert type(out) is type(native)
        smd = nw.from_native(out)["smd"].to_numpy()
        assert np.all(np.abs(smd) < 0.1) == randomized


# ------------------------------------------------------------------ uplift


@pytest.mark.parametrize("randomized", [True, False])
def test_uplift_model_finds_the_right_customers(backend: str, randomized: bool) -> None:
    train, _ = simulate(backend, n_customers=8000, seed=1, randomized=randomized)
    test, _ = simulate(backend, n_customers=8000, seed=2)
    model = UpliftModel().fit(train, "treated", "spend", COVARIATES, randomized=randomized)
    out = model.predict(test)
    assert type(out) is type(test)
    f = nw.from_native(out)
    assert np.corrcoef(f["uplift"].to_numpy(), f["true_uplift"].to_numpy())[0, 1] > 0.9

    table = nw.from_native(uplift_by_group(out, "treated", "spend"))
    assert table["group"].to_list() == [1, 2, 3, 4, 5]
    assert table["actual"].to_list()[0] > table["actual"].to_list()[-1] + 10
    assert table["n_treated"].sum() + table["n_control"].sum() == len(f)

    curve = nw.from_native(uplift_curve(out, "treated", "spend", points=10))
    half = curve.filter(nw.col("share") >= 0.5).rows(named=True)[0]
    assert half["gain"] > 1.3 * half["gain_random"]
    effect = campaign_effect(test, "treated", "spend", randomized=True)
    last = curve.rows(named=True)[-1]
    assert last["share"] == 1.0
    assert last["gain"] == pytest.approx(effect["effect"] * len(f)) == last["gain_random"]
    assert last["ci_upper"] == pytest.approx(effect["ci_upper"] * len(f))


def test_uplift_ties_are_never_split(backend: str) -> None:
    _, f = simulate(backend, n_customers=1000)
    f = f.with_columns((nw.col("recency") > 90).cast(nw.Int64).alias("uplift"))
    high = int(f["uplift"].sum())
    curve = nw.from_native(uplift_curve(f.to_native(), "treated", "spend"))
    assert curve["n_customers"].to_list() == [0, high, 1000]
    table = nw.from_native(uplift_by_group(f.to_native(), "treated", "spend"))
    assert sorted((table["n_treated"] + table["n_control"]).to_list()) == sorted(
        [high, 1000 - high]
    )


def test_uplift_group_without_controls() -> None:
    data = {"d": [1, 1, 1, 0, 0, 1], "y": [1.0] * 6, "uplift": [3.0, 3.0, 3.0, 1.0, 1.0, 1.0]}
    out = nw.from_native(
        uplift_by_group(nw.from_dict(data, backend="polars").to_native(), "d", "y", groups=2)
    )
    assert out["actual"].to_list() == [None, None]
    assert out["predicted"].to_list() == [3.0, 1.0]


def test_uplift_errors() -> None:
    native, _ = simulate(n_customers=200)
    with pytest.raises(RuntimeError, match="not fitted"):
        UpliftModel().predict(native)
    with pytest.raises(ValueError, match="covariates"):
        UpliftModel().fit(native, "treated", "spend", [], randomized=True)
    scored = UpliftModel(effect_model=Constant()).fit(
        native, "treated", "spend", COVARIATES, randomized=True
    )
    out = scored.predict(native)
    with pytest.raises(ValueError, match="groups"):
        uplift_by_group(out, "treated", "spend", groups=1)
    with pytest.raises(ValueError, match="points"):
        uplift_curve(out, "treated", "spend", points=0)
