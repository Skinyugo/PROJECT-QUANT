"""The calendar interface shared by all asset classes."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Protocol

from mats.core.enums import BarInterval
from mats.core.time import ensure_utc, floor_to


class SessionCalendar(Protocol):
    """Trading sessions of one venue or market.

    A *session* is identified by its local trading date. ``session_close(day)`` is the end of that
    session's daily bar, which is the ``event_time`` of daily bars in the store.
    """

    name: str

    def is_session(self, day: date) -> bool:
        """Return True if ``day`` is a trading session."""
        ...

    def sessions(self, start: date, end: date) -> list[date]:
        """Return the sessions between ``start`` and ``end``, both inclusive."""
        ...

    def session_open(self, day: date) -> datetime:
        """Return the UTC start of session ``day``."""
        ...

    def session_close(self, day: date) -> datetime:
        """Return the UTC end of session ``day`` (the daily bar's ``event_time``)."""
        ...

    def is_open(self, ts: datetime) -> bool:
        """Return True if the market is trading at instant ``ts``."""
        ...


def previous_session(calendar: SessionCalendar, day: date, max_lookback_days: int = 15) -> date:
    """Return the last session strictly before ``day``.

    Raises:
        LookupError: No session within ``max_lookback_days`` (a calendar misconfiguration).
    """
    for offset in range(1, max_lookback_days + 1):
        candidate = day - timedelta(days=offset)
        if calendar.is_session(candidate):
            return candidate
    raise LookupError(f"{calendar.name}: no session in the {max_lookback_days} days before {day}")


def last_close_at_or_before(calendar: SessionCalendar, ts: datetime, max_lookback_days: int = 15) -> datetime:
    """Return the latest session close at or before ``ts``.

    Raises:
        LookupError: No session close within ``max_lookback_days``.
    """
    utc = ensure_utc(ts)
    day = utc.date() + timedelta(days=1)  # session dates can run ahead of the UTC date (FX, crypto)
    for offset in range(max_lookback_days + 2):
        candidate = day - timedelta(days=offset)
        if calendar.is_session(candidate):
            close = calendar.session_close(candidate)
            if close <= utc:
                return close
    raise LookupError(f"{calendar.name}: no session close in the {max_lookback_days} days before {utc}")


def expected_bar_ends(
    calendar: SessionCalendar, start: datetime, end: datetime, interval: BarInterval
) -> list[datetime]:
    """Return the bar end times a complete feed would deliver in ``(start, end]``.

    Daily bars end at session closes. Intraday bars sit on a UTC grid of ``interval.duration`` and are
    expected when the market is open at the bar's midpoint, which handles session edges on whole hours.

    Args:
        calendar: The instrument's session calendar.
        start: Exclusive lower bound.
        end: Inclusive upper bound.
        interval: Bar length.

    Returns:
        Expected bar end times in ascending order.
    """
    lo, hi = ensure_utc(start), ensure_utc(end)
    if hi <= lo:
        return []
    if interval is BarInterval.D1:
        days = calendar.sessions(lo.date() - timedelta(days=2), hi.date() + timedelta(days=2))
        return [c for c in (calendar.session_close(d) for d in days) if lo < c <= hi]
    step = interval.duration
    ends: list[datetime] = []
    bar_end = floor_to(lo, step) + step
    while bar_end <= hi:
        if calendar.is_open(bar_end - step / 2):
            ends.append(bar_end)
        bar_end += step
    return ends
