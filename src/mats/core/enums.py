"""Closed vocabularies shared across the platform."""

from __future__ import annotations

from datetime import timedelta
from enum import StrEnum


class AssetClass(StrEnum):
    """Asset classes, each with its own calendar, cost model, and risk limits."""

    ETF = "ETF"
    EQUITY = "EQUITY"
    FX = "FX"
    CRYPTO_SPOT = "CRYPTO_SPOT"
    CRYPTO_PERP = "CRYPTO_PERP"
    FUTURE = "FUTURE"
    INDEX = "INDEX"


class BarInterval(StrEnum):
    """Bar lengths. Daily bars are defined by a session calendar, intraday bars by a fixed duration."""

    M1 = "1m"
    M5 = "5m"
    M15 = "15m"
    M30 = "30m"
    H1 = "1h"
    H4 = "4h"
    D1 = "1d"

    @property
    def is_intraday(self) -> bool:
        """True for fixed-duration bars shorter than a day."""
        return self is not BarInterval.D1

    @property
    def duration(self) -> timedelta:
        """Fixed length of an intraday bar.

        Raises:
            ValueError: For daily bars, whose span depends on the instrument's session calendar.
        """
        if self is BarInterval.D1:
            raise ValueError("daily bar length depends on the session calendar; use the calendar instead")
        return _DURATIONS[self]


_DURATIONS = {
    BarInterval.M1: timedelta(minutes=1),
    BarInterval.M5: timedelta(minutes=5),
    BarInterval.M15: timedelta(minutes=15),
    BarInterval.M30: timedelta(minutes=30),
    BarInterval.H1: timedelta(hours=1),
    BarInterval.H4: timedelta(hours=4),
}
