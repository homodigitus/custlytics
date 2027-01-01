from datetime import datetime

import matplotlib
import narwhals as nw
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt

import custlytics as cl
from custlytics.causal import uplift_curve
from custlytics.clv import BetaGeoFitter, ParetoNBDFitter
from custlytics.plotting import (
    plot_cohort_retention,
    plot_holdout,
    plot_rfm_segments,
    plot_survival,
    plot_uplift_curve,
)


@pytest.fixture(autouse=True)
def close_figures():  # type: ignore[no-untyped-def]
    yield
    plt.close("all")


@pytest.mark.parametrize("wide", [False, True])
def test_cohort_heatmap(tx, wide: bool) -> None:  # type: ignore[no-untyped-def]
    ax = plot_cohort_retention(cl.cohort_retention(tx, "customer_id", "date", wide=wide))
    cells = {(t.get_position()[1] - 0.5, t.get_position()[0] - 0.5): t.get_text() for t in ax.texts}
    # Jan, period 1 was observed with nobody active -> 0%. Feb, period 2 is the future -> blank.
    assert cells == {(0, 0): "100%", (0, 1): "0%", (0, 2): "33%", (1, 0): "100%", (1, 1): "100%"}
    assert [t.get_text() for t in ax.get_yticklabels()] == ["2025-01  (n=3)", "2025-02  (n=1)"]


def test_cohort_heatmap_weekly_on_given_axes(tx) -> None:  # type: ignore[no-untyped-def]
    _, ax = plt.subplots()
    weekly = cl.cohort_retention(tx, "customer_id", "date", period="W")
    assert plot_cohort_retention(weekly, ax=ax, annotate=False, title="Weekly") is ax
    assert not ax.texts and ax.get_title(loc="left") == "Weekly"
    assert ax.get_xlabel().startswith("Week")
    empty = nw.from_native(weekly).head(0).to_native()
    with pytest.raises(ValueError, match="empty"):
        plot_cohort_retention(empty)


def test_rfm_segments(tx) -> None:  # type: ignore[no-untyped-def]
    ax = plot_rfm_segments(cl.rfm(tx, "customer_id", "date", "amount"))
    assert sum(bar.get_width() for bar in ax.patches) == 4


def test_holdout_plot() -> None:
    tx = cl.generate_transactions(n_customers=500, backend="polars")
    split = cl.calibration_and_holdout_data(tx, "customer_id", "date", datetime(2025, 9, 30))
    bgf, pnbd = BetaGeoFitter().fit(split), ParetoNBDFitter().fit(split)
    assert len(plot_holdout(split, bgf).lines) == 2
    ax = plot_holdout(split, {"BG/NBD": bgf, "Pareto/NBD": pnbd}, max_frequency=3)
    assert ax.get_legend_handles_labels()[1] == ["Actual", "BG/NBD", "Pareto/NBD"]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["0", "1", "2", "3+"]
    with pytest.raises(ValueError, match="models"):
        plot_holdout(split, {})


def test_survival_plot(tx) -> None:  # type: ignore[no-untyped-def]
    repeat = cl.time_to_repeat(tx, "customer_id", "date")
    curve = cl.kaplan_meier(repeat)
    ax = plot_survival(curve, max_time=20)
    assert ax.get_xlim() == (0, 20) and ax.get_legend() is None
    down = list(ax.lines[0].get_ydata())
    up = list(plot_survival(curve, cumulative=True, ci=False).lines[0].get_ydata())
    assert up == pytest.approx([1 - v for v in down])

    grouped = nw.from_native(repeat).with_columns(nw.col("customer_id").alias("group"))
    by = cl.kaplan_meier(grouped.to_native(), by="group")
    labels = plot_survival(by).get_legend_handles_labels()[1]
    assert labels == ["A", "B", "C", "D"]


def test_survival_plot_errors() -> None:
    import polars as pl

    data = pl.DataFrame({"duration": [1.0] * 5, "event": [True] * 5, "g": list("abcde")})
    with pytest.raises(ValueError, match="At most 4"):
        plot_survival(cl.kaplan_meier(data, by="g"))
    curve = cl.kaplan_meier(data)
    with pytest.raises(ValueError, match="empty"):
        plot_survival(curve.head(0))
    with pytest.raises(ValueError, match="one group"):
        plot_survival(curve.with_columns(x=1, y=2))


def test_uplift_plot() -> None:
    data = cl.generate_campaign(n_customers=500, backend="polars").rename({"true_uplift": "uplift"})
    curve = uplift_curve(data, "treated", "spend", points=10)
    ax = plot_uplift_curve(curve)
    assert list(ax.lines[0].get_ydata()) == curve["gain"].to_list()
    assert len(plot_uplift_curve(curve, ci=False, title="T").collections) == 0
