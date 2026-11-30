"""Individual data-quality checks on one instrument's bars.

Severity policy: ``error`` means the data must not be traded on (the risk engine halts the instrument);
``warning`` means a human should look (a 9-sigma move can be real); ``info`` is bookkeeping.

The outlier check uses only past returns (a trailing window ending at ``t - 1``), so running it in live
trading flags exactly what a backtest would have flagged at the same moment.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Literal

import numpy as np
import polars as pl

from mats.core.enums import BarInterval
from mats.core.time import ensure_utc
from mats.data.calendars.base import SessionCalendar, expected_bar_ends
from mats.data.flags import QualityFlag

Severity = Literal["info", "warning", "error"]


@dataclass(frozen=True)
class QualityEvent:
    """One finding about one subject (instrument or series)."""

    subject: str
    check: str
    severity: Severity
    event_time: datetime | None
    detected_at: datetime
    flag: QualityFlag = QualityFlag.NONE
    detail: dict[str, object] = field(default_factory=dict)


def _ordered(bars: pl.DataFrame) -> pl.DataFrame:
    return bars.sort("event_time")


def check_ohlc(bars: pl.DataFrame, subject: str, detected_at: datetime) -> list[QualityEvent]:
    """Flag bars whose high/low do not bracket open and close (error)."""
    bad = _ordered(bars).filter(
        (pl.col("low") > pl.min_horizontal("open", "close"))
        | (pl.col("high") < pl.max_horizontal("open", "close"))
        | (pl.col("low") > pl.col("high"))
    )
    return [
        QualityEvent(
            subject,
            "ohlc_consistency",
            "error",
            row["event_time"],
            detected_at,
            QualityFlag.OHLC_INCONSISTENT,
            {"open": row["open"], "high": row["high"], "low": row["low"], "close": row["close"]},
        )
        for row in bad.iter_rows(named=True)
    ]


def check_non_positive(
    bars: pl.DataFrame, subject: str, detected_at: datetime, *, allow_negative: bool = False
) -> list[QualityEvent]:
    """Flag zero or negative prices (error). Futures such as CL may set ``allow_negative``."""
    condition = (
        pl.col("close") == 0 if allow_negative else pl.min_horizontal("open", "high", "low", "close") <= 0
    )
    return [
        QualityEvent(
            subject,
            "non_positive",
            "error",
            row["event_time"],
            detected_at,
            QualityFlag.NON_POSITIVE,
            {"close": row["close"]},
        )
        for row in _ordered(bars).filter(condition).iter_rows(named=True)
    ]


def check_gaps(
    bars: pl.DataFrame,
    subject: str,
    calendar: SessionCalendar,
    interval: BarInterval,
    *,
    start: datetime,
    end: datetime,
    detected_at: datetime,
) -> list[QualityEvent]:
    """Report expected bars missing in ``(start, end]`` (warning), one event per missing bar end."""
    present = set(bars["event_time"].to_list())
    missing = [t for t in expected_bar_ends(calendar, start, end, interval) if t not in present]
    return [
        QualityEvent(
            subject, "gap", "warning", t, detected_at, QualityFlag.GAP_BEFORE, {"interval": interval.value}
        )
        for t in missing
    ]


def check_stale(
    latest_bar_end: datetime | None,
    subject: str,
    calendar: SessionCalendar,
    interval: BarInterval,
    now: datetime,
    *,
    latency: timedelta,
    max_missed: int = 0,
) -> QualityEvent | None:
    """Return an error event when more than ``max_missed`` expected bars should have arrived since the latest.

    A bar is expected to have arrived once ``latency`` has passed after its end, so the check counts expected
    bar ends in ``(latest_bar_end, now - latency]``. No data at all is always stale.
    """
    stamp = ensure_utc(now)
    if latest_bar_end is None:
        return QualityEvent(subject, "stale", "error", None, stamp, QualityFlag.STALE, {"reason": "no data"})
    due = expected_bar_ends(calendar, latest_bar_end, stamp - latency, interval)
    if len(due) <= max_missed:
        return None
    return QualityEvent(
        subject,
        "stale",
        "error",
        latest_bar_end,
        stamp,
        QualityFlag.STALE,
        {"missed_bars": len(due), "first_missing": due[0].isoformat()},
    )


def check_outliers(
    bars: pl.DataFrame,
    subject: str,
    detected_at: datetime,
    *,
    window: int = 60,
    min_periods: int = 20,
    threshold: float = 8.0,
) -> list[QualityEvent]:
    """Flag log returns whose robust z-score against the trailing window exceeds ``threshold`` (warning).

    The scale is the median absolute deviation (times 1.4826) of the previous ``window`` returns, so the bar
    being tested never contributes to its own baseline.
    """
    ordered = _ordered(bars)
    closes = ordered["close"].to_numpy()
    times = ordered["event_time"].to_list()
    if len(closes) < min_periods + 2 or np.any(closes <= 0):
        return []
    returns = np.diff(np.log(closes))
    events: list[QualityEvent] = []
    for i in range(min_periods, len(returns)):
        history = returns[max(0, i - window) : i]
        median = float(np.median(history))
        mad = float(np.median(np.abs(history - median))) * 1.4826
        if mad <= 0:
            continue
        z = (returns[i] - median) / mad
        if abs(z) > threshold:
            events.append(
                QualityEvent(
                    subject,
                    "outlier",
                    "warning",
                    times[i + 1],
                    detected_at,
                    QualityFlag.OUTLIER,
                    {"log_return": float(returns[i]), "robust_z": float(z)},
                )
            )
    return events


def check_cross_source(
    primary: pl.DataFrame,
    secondary: pl.DataFrame,
    subject: str,
    detected_at: datetime,
    *,
    tolerance_bps: float,
) -> list[QualityEvent]:
    """Flag bars whose closes differ between two sources by more than ``tolerance_bps`` (warning)."""
    joined = primary.select("event_time", "close").join(
        secondary.select("event_time", pl.col("close").alias("close_2")), on="event_time", how="inner"
    )
    diffs = joined.with_columns(
        ((pl.col("close") - pl.col("close_2")).abs() / pl.col("close").abs() * 10_000).alias("bps")
    ).filter(pl.col("bps") > tolerance_bps)
    return [
        QualityEvent(
            subject,
            "cross_source",
            "warning",
            row["event_time"],
            detected_at,
            QualityFlag.CROSS_SOURCE_MISMATCH,
            {"close": row["close"], "other_close": row["close_2"], "diff_bps": row["bps"]},
        )
        for row in diffs.sort("event_time").iter_rows(named=True)
    ]
