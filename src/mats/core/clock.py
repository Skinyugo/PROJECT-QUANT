"""Injectable clocks so that backtest, paper, and live code read "now" from the same interface."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Protocol

from mats.core.time import ensure_utc


class Clock(Protocol):
    """Source of the current UTC time."""

    def now(self) -> datetime:
        """Return the current instant as an aware UTC datetime."""
        ...


class SystemClock:
    """Wall-clock time from the operating system."""

    def now(self) -> datetime:
        """Return the system time in UTC."""
        return datetime.now(UTC)


class FixedClock:
    """A clock that only moves when told to; used by tests and by the backtest engine."""

    def __init__(self, start: datetime) -> None:
        """Create a clock fixed at ``start`` (must be timezone-aware)."""
        self._now = ensure_utc(start)

    def now(self) -> datetime:
        """Return the current simulated instant."""
        return self._now

    def set(self, ts: datetime) -> None:
        """Move the clock to ``ts``. Moving backwards is rejected: simulated time is monotonic."""
        utc = ensure_utc(ts)
        if utc < self._now:
            raise ValueError(f"clock cannot move backwards: {utc.isoformat()} < {self._now.isoformat()}")
        self._now = utc

    def advance(self, delta: timedelta) -> None:
        """Move the clock forward by a non-negative ``delta``."""
        self.set(self._now + delta)
