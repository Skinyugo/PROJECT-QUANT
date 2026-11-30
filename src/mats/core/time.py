"""Timestamp discipline: every timestamp inside MATS is a timezone-aware UTC ``datetime``.

Local times exist only at the edges (exchange schedules, release calendars, user-facing reports) and are
converted with IANA zones so daylight-saving transitions are handled by ``zoneinfo``, not by hand.
"""

from __future__ import annotations

import re
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from mats.core.errors import NaiveDatetimeError

NEW_YORK = ZoneInfo("America/New_York")
CHICAGO = ZoneInfo("America/Chicago")
NAIROBI = ZoneInfo("Africa/Nairobi")

__all__ = [
    "CHICAGO",
    "NAIROBI",
    "NEW_YORK",
    "UTC",
    "at_local",
    "ensure_utc",
    "floor_to",
    "local_date",
    "parse_utc",
    "utc_midnight",
]

# RFC 3339 with an explicit offset or "Z"; fractional seconds of any length (OANDA sends nanoseconds).
_RFC3339 = re.compile(
    r"^(?P<base>\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2})(?P<frac>\.\d+)?(?P<tz>Z|[+-]\d{2}:?\d{2})$"
)


def ensure_utc(ts: datetime) -> datetime:
    """Return ``ts`` converted to UTC.

    Args:
        ts: An aware datetime in any zone.

    Returns:
        The same instant with ``tzinfo=UTC``.

    Raises:
        NaiveDatetimeError: ``ts`` has no timezone. Naive values are ambiguous and never guessed.
    """
    if ts.tzinfo is None or ts.utcoffset() is None:
        raise NaiveDatetimeError(f"timezone-naive datetime is not allowed: {ts!r}")
    return ts.astimezone(UTC)


def parse_utc(value: str) -> datetime:
    """Parse an RFC 3339 timestamp that carries an offset, returning UTC.

    Fractional seconds beyond microseconds are truncated, never rounded, so a parsed time is never later
    than the source time.

    Args:
        value: For example ``2024-01-02T00:00:00.000000000Z`` or ``2024-01-02 09:30:00-05:00``.

    Returns:
        The instant in UTC.

    Raises:
        NaiveDatetimeError: The string has no offset.
    """
    match = _RFC3339.match(value.strip())
    if match is None:
        raise NaiveDatetimeError(f"timestamp must carry a UTC offset or 'Z': {value!r}")
    frac = (match.group("frac") or "")[:7]  # "." plus at most 6 digits
    tz = match.group("tz")
    tz = "+00:00" if tz == "Z" else tz
    return ensure_utc(datetime.fromisoformat(f"{match.group('base')}{frac}{tz}"))


def at_local(day: date, clock_time: time, tz: ZoneInfo) -> datetime:
    """Return the UTC instant of a wall-clock time on a local calendar date.

    Args:
        day: Local calendar date.
        clock_time: Local wall-clock time (no tzinfo).
        tz: IANA zone of the wall clock.

    Returns:
        The instant in UTC. For wall-clock times repeated at a fall-back transition, the first occurrence.
    """
    return datetime.combine(day, clock_time, tzinfo=tz).astimezone(UTC)


def local_date(ts: datetime, tz: ZoneInfo) -> date:
    """Return the calendar date of instant ``ts`` as seen in zone ``tz``."""
    return ensure_utc(ts).astimezone(tz).date()


def utc_midnight(day: date) -> datetime:
    """Return 00:00 UTC on ``day``."""
    return datetime.combine(day, time(0), tzinfo=UTC)


def floor_to(ts: datetime, step: timedelta) -> datetime:
    """Floor a UTC instant to a multiple of ``step`` since the Unix epoch (for intraday bar grids)."""
    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    utc = ensure_utc(ts)
    return epoch + ((utc - epoch) // step) * step
