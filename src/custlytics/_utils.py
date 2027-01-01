"""Internal helpers shared across modules."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import narwhals as nw
from narwhals.typing import IntoDataFrameT

SECONDS_PER_DAY = 86_400
_FREQ_DAYS = {"D": 1, "W": 7}


def to_frame(df: IntoDataFrameT, required: list[str]) -> nw.DataFrame[Any]:
    """Wrap a native pandas/polars DataFrame and validate required columns."""
    frame = nw.from_native(df, eager_only=True)
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise KeyError(f"Missing column(s): {missing}. Available: {frame.columns}")
    return frame


def freq_to_days(freq: str) -> int:
    """Convert a period code ("D" or "W") into a number of days."""
    try:
        return _FREQ_DAYS[freq]
    except KeyError:
        raise ValueError(f"freq must be one of {sorted(_FREQ_DAYS)}, got {freq!r}") from None


def days_between(start: nw.Expr, end: nw.Expr) -> nw.Expr:
    """Elapsed days (float) between two datetime expressions."""
    return (end - start).dt.total_seconds() / SECONDS_PER_DAY


def resolve_end(
    frame: nw.DataFrame[Any], datetime_col: str, observation_period_end: datetime | None
) -> datetime:
    """Default the observation end to the latest transaction date."""
    if observation_period_end is not None:
        return observation_period_end
    end: datetime = frame.select(nw.col(datetime_col).max()).item()
    return end


def start_of_day(moment: datetime) -> datetime:
    """Midnight at the start of the given day."""
    return moment.replace(hour=0, minute=0, second=0, microsecond=0)


def same_backend(frame: nw.DataFrame[Any], data: dict[str, list[Any]]) -> nw.DataFrame[Any]:
    """Build a small frame on the same backend (pandas/polars) as ``frame``."""
    return nw.from_dict(data, backend=nw.get_native_namespace(frame))
