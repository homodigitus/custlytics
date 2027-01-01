"""Ready-made matplotlib charts (needs ``custlytics[plot]``).

Every function draws on ``ax`` if given, otherwise on a new figure, and returns the Axes::

    from custlytics.plotting import plot_cohort_retention

    ax = plot_cohort_retention(cl.cohort_retention(tx, "customer_id", "date"))
    ax.figure.savefig("cohorts.png", dpi=150)
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any

try:
    import matplotlib.pyplot as plt
    from matplotlib.axes import Axes
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import PercentFormatter
except ImportError as e:  # pragma: no cover
    raise ImportError('custlytics.plotting needs matplotlib: pip install "custlytics[plot]"') from e

import narwhals as nw

from custlytics._utils import to_frame
from custlytics.rfm import SEGMENTS

if TYPE_CHECKING:
    from custlytics.clv import TransactionModel

_INK, _MUTED, _GRID = "#14213D", "#4B5563", "#E5E7EB"
_TEAL = "#0D9488"
_MODEL_COLORS = (_TEAL, "#C2410C", "#4F46E5")
_RETENTION = LinearSegmentedColormap.from_list(
    "custlytics", ["#F0FDFA", "#99F6E4", "#2DD4BF", "#0D9488", "#115E59"]
)


def _axes(ax: Axes | None, width: float, height: float) -> Axes:
    if ax is None:
        _, ax = plt.subplots(figsize=(width, height), layout="constrained")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(_GRID)
    ax.tick_params(length=0, colors=_MUTED)
    return ax


def _title(ax: Axes, title: str) -> None:
    ax.set_title(title, loc="left", color=_INK, fontweight="bold")


def plot_cohort_retention(
    cohorts: Any, ax: Axes | None = None, *, annotate: bool = True, title: str | None = None
) -> Axes:
    """Heatmap of a :func:`custlytics.cohort_retention` table (long or wide).

    Period 0 is always 100%, so the colour scale runs from 0 to the highest later retention.
    Periods in which nobody came back show as 0%; periods that are still in the future for a
    cohort stay blank.
    """
    labels, sizes, values, unit = _retention_matrix(cohorts)
    n_rows, n_cols = len(values), len(values[0])
    ax = _axes(ax, 2.0 + 0.62 * n_cols, 1.3 + 0.42 * n_rows)
    ax.spines["bottom"].set_visible(False)

    later = [v for row in values for v in row[1:] if v is not None]
    top = max(later, default=0.0) or 1.0
    cells = [[float("nan") if v is None else v for v in row] for row in values]
    # White cell edges leave a small gap between neighbouring cells.
    mesh = ax.pcolormesh(cells, cmap=_RETENTION, vmin=0, vmax=top, edgecolors="white", linewidth=2)
    ax.invert_yaxis()
    if annotate:
        for i, row in enumerate(values):
            for j, v in enumerate(row):
                if v is not None:
                    color = "white" if v / top > 0.7 else _INK
                    ax.text(
                        j + 0.5, i + 0.5, f"{v:.0%}", ha="center", va="center", color=color, size=8
                    )
    step = max(1, n_cols // 20)
    ax.set_xticks(
        [j + 0.5 for j in range(0, n_cols, step)], [str(j) for j in range(0, n_cols, step)]
    )
    names = [f"{label}  (n={size:,})" for label, size in zip(labels, sizes, strict=True)]
    ax.set_yticks([i + 0.5 for i in range(n_rows)], names)
    ax.set_xlabel(f"{unit}s since first purchase", color=_MUTED)
    bar = ax.figure.colorbar(
        mesh,
        ax=ax,
        format=PercentFormatter(1, decimals=0),
        shrink=0.8,
        pad=0.02,
        extend="max",
        extendfrac=0.03,
    )
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, colors=_MUTED)
    _title(ax, title or "Retention by acquisition cohort")
    return ax


def _retention_matrix(cohorts: Any) -> tuple[list[str], list[int], list[list[float | None]], str]:
    frame = to_frame(cohorts, ["cohort", "cohort_size"])
    if frame.is_empty():
        raise ValueError("The cohort table is empty")
    size: dict[datetime, int] = {}
    seen: dict[datetime, dict[int, float]] = {}
    is_long = "period_number" in frame.columns
    for row in frame.sort("cohort").rows(named=True):
        cohort = row["cohort"]
        size[cohort] = int(row["cohort_size"])
        periods = seen.setdefault(cohort, {})
        if is_long:
            periods[int(row["period_number"])] = float(row["retention"])
        else:
            for key, v in row.items():
                if key not in ("cohort", "cohort_size") and v is not None and v == v:
                    periods[int(key)] = float(v)

    monthly = all(c.day == 1 for c in size)

    def position(c: datetime) -> int:
        return c.year * 12 + c.month if monthly else c.toordinal() // 7

    # Last period with any activity: everything after it has not been observed yet.
    last = max(position(c) + max(p) for c, p in seen.items())
    n_cols = last - min(position(c) for c in size) + 1
    values = [
        [p.get(j, 0.0) if position(c) + j <= last else None for j in range(n_cols)]
        for c, p in seen.items()
    ]
    labels = [c.strftime("%Y-%m" if monthly else "%Y-%m-%d") for c in size]
    return labels, list(size.values()), values, "Month" if monthly else "Week"


def plot_rfm_segments(rfm: Any, ax: Axes | None = None, *, title: str | None = None) -> Axes:
    """Customers per segment, from the output of :func:`custlytics.rfm`."""
    frame = to_frame(rfm, ["segment"])
    counts = dict(frame.group_by("segment").agg(nw.len().alias("n")).rows())
    total = sum(counts.values())
    order = sorted(set(SEGMENTS.values()), key=lambda s: (counts.get(s, 0), s))
    ax = _axes(ax, 7.5, 4.2)
    ax.barh(
        [s.replace("_", " ") for s in order], [counts.get(s, 0) for s in order], 0.6, color=_TEAL
    )
    for i, s in enumerate(order):
        n = counts.get(s, 0)
        share = n / total if total else 0
        ax.annotate(
            f"{n:,}  ({share:.0%})",
            (n, i),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            color=_MUTED,
            size=9,
        )
    ax.margins(x=0.15)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    _title(ax, title or "Customers by RFM segment")
    return ax


def plot_holdout(
    split: Any,
    models: TransactionModel | dict[str, TransactionModel],
    ax: Axes | None = None,
    *,
    max_frequency: int = 7,
    title: str | None = None,
) -> Axes:
    """Actual against predicted holdout purchases, by number of calibration purchases.

    Pass one fitted model, or up to three as ``{"label": model}`` to compare them.
    """
    from custlytics.diagnostics import holdout_by_frequency

    named = models if isinstance(models, dict) else {"Predicted": models}
    if not 1 <= len(named) <= len(_MODEL_COLORS):
        raise ValueError(f"Pass 1 to {len(_MODEL_COLORS)} models")
    ax = _axes(ax, 7.5, 4.5)
    for i, ((name, model), color) in enumerate(zip(named.items(), _MODEL_COLORS, strict=False)):
        table = nw.from_native(holdout_by_frequency(split, model, max_frequency), eager_only=True)
        x = table["frequency_cal"].to_list()
        if i == 0:
            ax.plot(x, table["actual"].to_list(), "-o", color=_INK, lw=2, ms=6, label="Actual")
            ax.set_xticks(x, [f"{v}+" if v == max_frequency else str(v) for v in x])
        marker = "s^D"[i]
        ax.plot(
            x,
            table["predicted"].to_list(),
            ls="-",
            marker=marker,
            color=color,
            lw=2,
            ms=6,
            label=name,
        )
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=_GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Repeat purchases in calibration period", color=_MUTED)
    ax.set_ylabel("Mean purchases in holdout", color=_MUTED)
    ax.legend(frameon=False, labelcolor=_MUTED)
    _title(ax, title or "Holdout: actual vs predicted")
    return ax
