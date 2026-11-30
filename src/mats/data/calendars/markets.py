"""Concrete calendars: US equities, FX, crypto, and CME energy settlement days."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from functools import cache
from typing import Any

import exchange_calendars as xc
import pandas as pd

from mats.core.errors import ConfigError
from mats.core.time import NEW_YORK, at_local, ensure_utc, utc_midnight

# exchange_calendars computes sessions eagerly; this start covers every ETF in the initial universe.
_XNYS_START = "1993-01-04"


@cache
def _xnys() -> Any:
    return xc.get_calendar("XNYS", start=_XNYS_START)


def _ts(day: date) -> pd.Timestamp:
    return pd.Timestamp(day)


class UsEquityCalendar:
    """NYSE sessions (holidays, early closes) from ``exchange_calendars``; used for US equities and ETFs."""

    name = "XNYS"

    def _check(self, day: date) -> None:
        cal = _xnys()
        if not (cal.first_session.date() <= day <= cal.last_session.date()):
            raise ConfigError(
                f"XNYS calendar covers {cal.first_session.date()}..{cal.last_session.date()}, not {day}"
            )

    def is_session(self, day: date) -> bool:
        """Return True on NYSE trading days."""
        self._check(day)
        return bool(_xnys().is_session(_ts(day)))

    def sessions(self, start: date, end: date) -> list[date]:
        """Return NYSE sessions in ``[start, end]``."""
        cal = _xnys()
        lo = max(start, cal.first_session.date())
        hi = min(end, cal.last_session.date())
        if hi < lo:
            return []
        return [ts.date() for ts in cal.sessions_in_range(_ts(lo), _ts(hi))]

    def session_open(self, day: date) -> datetime:
        """Return the regular-hours open (09:30 ET) in UTC."""
        self._check(day)
        opened: pd.Timestamp = _xnys().session_open(_ts(day))
        return ensure_utc(opened.to_pydatetime())

    def session_close(self, day: date) -> datetime:
        """Return the close in UTC: 16:00 ET, or 13:00 ET on early-close days."""
        self._check(day)
        closed: pd.Timestamp = _xnys().session_close(_ts(day))
        return ensure_utc(closed.to_pydatetime())

    def is_open(self, ts: datetime) -> bool:
        """Return True during regular trading hours."""
        utc = ensure_utc(ts)
        day = utc.astimezone(NEW_YORK).date()
        if not self.is_session(day):
            return False
        return self.session_open(day) <= utc < self.session_close(day)


class FxCalendar:
    """FX trades 24/5. Session ``d`` runs from 17:00 New York on the previous day to 17:00 on ``d``.

    The week opens Sunday 17:00 and closes Friday 17:00 New York time. 25 December and 1 January are
    treated as non-sessions because broker feeds are thin or closed; bars on those days are tolerated but
    not expected.
    """

    name = "FX24X5"
    _boundary = time(17, 0)
    _excluded = frozenset({(12, 25), (1, 1)})

    def is_session(self, day: date) -> bool:
        """Return True for Monday to Friday except the excluded holidays."""
        return day.weekday() < 5 and (day.month, day.day) not in self._excluded

    def sessions(self, start: date, end: date) -> list[date]:
        """Return sessions in ``[start, end]``."""
        return [d for d in _days(start, end) if self.is_session(d)]

    def session_open(self, day: date) -> datetime:
        """Return 17:00 New York on the calendar day before ``day``, in UTC."""
        return at_local(day - timedelta(days=1), self._boundary, NEW_YORK)

    def session_close(self, day: date) -> datetime:
        """Return 17:00 New York on ``day``, in UTC."""
        return at_local(day, self._boundary, NEW_YORK)

    def is_open(self, ts: datetime) -> bool:
        """Return True if the instant falls inside a session."""
        local = ensure_utc(ts).astimezone(NEW_YORK)
        session_day = local.date() if local.time() < self._boundary else local.date() + timedelta(days=1)
        return self.is_session(session_day)


class CryptoCalendar:
    """Crypto trades continuously. Session ``d`` is the UTC day ``[d 00:00, d+1 00:00)``."""

    name = "CRYPTO24X7"

    def is_session(self, day: date) -> bool:
        """Every day is a session."""
        return True

    def sessions(self, start: date, end: date) -> list[date]:
        """Return every day in ``[start, end]``."""
        return list(_days(start, end))

    def session_open(self, day: date) -> datetime:
        """Return 00:00 UTC on ``day``."""
        return utc_midnight(day)

    def session_close(self, day: date) -> datetime:
        """Return 00:00 UTC on the following day."""
        return utc_midnight(day + timedelta(days=1))

    def is_open(self, ts: datetime) -> bool:
        """Always open."""
        ensure_utc(ts)
        return True


class CmeEnergyCalendar:
    """NYMEX energy (CL, MCL, BZ) settlement days.

    Settlement days are approximated by NYSE sessions: both close for the US market holidays, while
    CME's abbreviated Globex sessions on days such as Thanksgiving and MLK Day produce no settlement.
    The daily bar ends at the 14:30 ET settlement. Globex hours (Sunday 18:00 to Friday 17:00 ET, with a
    daily 17:00 to 18:00 break) define :meth:`is_open`.
    """

    name = "CME_ENERGY"
    settlement = time(14, 30)
    _globex_open = time(18, 0)
    _globex_close = time(17, 0)

    def __init__(self) -> None:
        """Create the calendar backed by NYSE sessions."""
        self._days = UsEquityCalendar()

    def is_session(self, day: date) -> bool:
        """Return True on settlement days."""
        return self._days.is_session(day)

    def sessions(self, start: date, end: date) -> list[date]:
        """Return settlement days in ``[start, end]``."""
        return self._days.sessions(start, end)

    def session_open(self, day: date) -> datetime:
        """Return the Globex open (18:00 ET the previous calendar day) in UTC."""
        return at_local(day - timedelta(days=1), self._globex_open, NEW_YORK)

    def session_close(self, day: date) -> datetime:
        """Return the 14:30 ET settlement time in UTC."""
        return at_local(day, self.settlement, NEW_YORK)

    def is_open(self, ts: datetime) -> bool:
        """Return True during Globex hours of a settlement day."""
        local = ensure_utc(ts).astimezone(NEW_YORK)
        if self._globex_close <= local.time() < self._globex_open:
            return False
        session_day = local.date() if local.time() < self._globex_close else local.date() + timedelta(days=1)
        return self.is_session(session_day)


def _days(start: date, end: date) -> list[date]:
    return [start + timedelta(days=i) for i in range((end - start).days + 1)]


__all__ = ["CmeEnergyCalendar", "CryptoCalendar", "FxCalendar", "UsEquityCalendar"]
