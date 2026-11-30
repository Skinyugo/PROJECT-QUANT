"""The daily decision schedule and decision-aligned bars.

All assets are sampled at one decision time (16:30 New York on NYSE sessions by default), so a
cross-asset feature never mixes, say, the crypto 00:00 UTC close with the 16:00 ET equity close.

:func:`align_to_decisions` turns intraday bars of a 24-hour market into daily bars that close exactly at
decision times. A bar is assigned to the first decision at or after its ``available_at``, not its
``event_time``: a bar that ended before a decision but arrived after it belongs to the next decision.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from itertools import pairwise
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from mats.core.errors import DataError
from mats.core.time import NEW_YORK, at_local, ensure_utc
from mats.data.calendars.base import SessionCalendar
from mats.data.calendars.markets import UsEquityCalendar

UTC_DATETIME = pl.Datetime("us", "UTC")
_REQUIRED = ("event_time", "available_at", "open", "high", "low", "close", "volume")


@dataclass(frozen=True)
class DecisionSchedule:
    """Decision instants: ``local_time`` in ``tz`` on every session of ``calendar``."""

    calendar: SessionCalendar = field(default_factory=UsEquityCalendar)
    local_time: time = time(16, 30)
    tz: ZoneInfo = NEW_YORK

    def at(self, day: date) -> datetime:
        """Return the decision instant on session ``day``.

        Raises:
            ValueError: ``day`` is not a session.
        """
        if not self.calendar.is_session(day):
            raise ValueError(f"{day} is not a {self.calendar.name} session")
        return at_local(day, self.local_time, self.tz)

    def times(self, start: date, end: date) -> list[datetime]:
        """Return decision instants for sessions in ``[start, end]``."""
        return [at_local(d, self.local_time, self.tz) for d in self.calendar.sessions(start, end)]

    def latest_at_or_before(self, ts: datetime) -> datetime:
        """Return the most recent decision instant at or before ``ts``.

        Raises:
            LookupError: No decision within the previous 15 days.
        """
        utc = ensure_utc(ts)
        local_day = utc.astimezone(self.tz).date()
        for candidate in reversed(self.times(local_day - timedelta(days=15), local_day)):
            if candidate <= utc:
                return candidate
        raise LookupError(f"no decision time in the 15 days before {utc.isoformat()}")


def align_to_decisions(bars: pl.DataFrame, decisions: Sequence[datetime]) -> pl.DataFrame:
    """Aggregate one instrument's intraday bars into bars that close at decision times.

    Decision ``k`` (for ``k >= 1``) receives every bar with ``decisions[k-1] < available_at <=
    decisions[k]``. Bars available at or before ``decisions[0]`` are dropped, so pass one extra leading
    decision. Decisions with no bars produce no row; quality monitors report the gap.

    Args:
        bars: Columns ``event_time``, ``available_at`` (UTC), ``open``, ``high``, ``low``, ``close``,
            ``volume``; one instrument only.
        decisions: Strictly increasing UTC decision instants.

    Returns:
        Columns ``event_time`` and ``available_at`` (both the decision instant), OHLCV, ``n_bars``, and
        ``last_bar_end`` (the latest constituent ``event_time``, for staleness checks).

    Raises:
        DataError: Missing columns, unsorted decisions, or a bar whose ``available_at`` precedes its
            ``event_time`` (impossible data that would hide leakage).
    """
    missing = [c for c in _REQUIRED if c not in bars.columns]
    if missing:
        raise DataError(f"align_to_decisions: missing columns {missing}")
    utc_decisions = [ensure_utc(d) for d in decisions]
    if any(b <= a for a, b in pairwise(utc_decisions)):
        raise DataError("align_to_decisions: decisions must be strictly increasing")
    if bars.filter(pl.col("available_at") < pl.col("event_time")).height:
        raise DataError("align_to_decisions: a bar is available before it ends")
    empty = pl.DataFrame(
        schema={
            "event_time": UTC_DATETIME,
            "available_at": UTC_DATETIME,
            "open": pl.Float64,
            "high": pl.Float64,
            "low": pl.Float64,
            "close": pl.Float64,
            "volume": pl.Float64,
            "n_bars": pl.UInt32,
            "last_bar_end": UTC_DATETIME,
        }
    )
    if len(utc_decisions) < 2 or bars.is_empty():
        return empty

    decision_series = pl.Series("decision", utc_decisions, dtype=UTC_DATETIME)
    decision_us = decision_series.dt.epoch("us").to_numpy()
    ordered = bars.sort("event_time")
    available_us = ordered["available_at"].cast(UTC_DATETIME).dt.epoch("us").to_numpy()
    index = np.searchsorted(decision_us, available_us, side="left")
    keep = (index >= 1) & (index < len(utc_decisions))
    if not keep.any():
        return empty

    assigned = ordered.with_columns(pl.Series("k", index)).filter(pl.Series(keep))
    grouped = (
        assigned.group_by("k", maintain_order=True)
        .agg(
            pl.col("open").first(),
            pl.col("high").max(),
            pl.col("low").min(),
            pl.col("close").last(),
            pl.col("volume").sum(),
            pl.len().cast(pl.UInt32).alias("n_bars"),
            pl.col("event_time").max().alias("last_bar_end"),
        )
        .sort("k")
    )
    stamps = decision_series.gather(grouped["k"])
    return grouped.select(
        stamps.alias("event_time"),
        stamps.alias("available_at"),
        pl.col("open").cast(pl.Float64),
        pl.col("high").cast(pl.Float64),
        pl.col("low").cast(pl.Float64),
        pl.col("close").cast(pl.Float64),
        pl.col("volume").cast(pl.Float64),
        "n_bars",
        pl.col("last_bar_end").cast(UTC_DATETIME),
    )
