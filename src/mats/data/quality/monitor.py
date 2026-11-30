"""Run every bar check for one instrument, standing at an as-of instant.

The monitor reads through ``bars_as_of`` like any other consumer, so it judges the data that was known at
``as_of``. Its report gives per-bar quality flags and a single ``tradable`` verdict that the risk engine
consumes: any ``error`` event makes the instrument untradable until the data is fixed.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta

from mats.core.enums import BarInterval
from mats.core.time import ensure_utc
from mats.data.calendars.base import SessionCalendar
from mats.data.flags import QualityFlag
from mats.data.quality.checks import (
    QualityEvent,
    check_gaps,
    check_non_positive,
    check_ohlc,
    check_outliers,
    check_stale,
)
from mats.data.store.base import PointInTimeStore


@dataclass(frozen=True)
class QualityReport:
    """Outcome of all checks for one instrument at one instant."""

    subject: str
    as_of: datetime
    events: tuple[QualityEvent, ...]

    @property
    def tradable(self) -> bool:
        """False if any check raised an ``error``."""
        return not any(e.severity == "error" for e in self.events)

    def flags_by_time(self) -> Mapping[datetime, QualityFlag]:
        """Combined flags per affected bar ``event_time``."""
        combined: dict[datetime, QualityFlag] = {}
        for event in self.events:
            if event.event_time is not None:
                combined[event.event_time] = combined.get(event.event_time, QualityFlag.NONE) | event.flag
        return combined

    def counts(self) -> dict[str, int]:
        """Number of events per check name."""
        totals: dict[str, int] = {}
        for event in self.events:
            totals[event.check] = totals.get(event.check, 0) + 1
        return totals


def run_bar_checks(
    store: PointInTimeStore,
    as_of: datetime,
    *,
    instrument_id: str,
    source: str,
    interval: BarInterval,
    calendar: SessionCalendar,
    lookback: timedelta,
    latency: timedelta,
    allow_negative: bool = False,
    max_missed: int = 0,
) -> QualityReport:
    """Check ``instrument_id``'s bars known at ``as_of`` over the trailing ``lookback`` window."""
    stamp = ensure_utc(as_of)
    start = stamp - lookback
    bars = store.bars_as_of(
        stamp, instrument_ids=[instrument_id], interval=interval.value, source=source, start=start
    )
    events: list[QualityEvent] = []
    if not bars.is_empty():
        events += check_ohlc(bars, instrument_id, stamp)
        events += check_non_positive(bars, instrument_id, stamp, allow_negative=allow_negative)
        events += check_gaps(
            bars, instrument_id, calendar, interval, start=start, end=stamp - latency, detected_at=stamp
        )
        events += check_outliers(bars, instrument_id, stamp)
    latest = None if bars.is_empty() else bars["event_time"].max()
    stale = check_stale(
        latest,  # type: ignore[arg-type]
        instrument_id,
        calendar,
        interval,
        stamp,
        latency=latency,
        max_missed=max_missed,
    )
    if stale is not None:
        events.append(stale)
    return QualityReport(instrument_id, stamp, tuple(events))
