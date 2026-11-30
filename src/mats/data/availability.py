"""Release-time rules: when each kind of data becomes available to our live pipeline.

Every rule errs late. A late ``available_at`` only withholds information from a backtest; an early one
leaks the future into it. Rules are tightened only with evidence from paper-trading arrival logs.

Federal agencies (CFTC, EIA, BLS) shift releases around US federal holidays, so those rules use the
federal holiday calendar rather than the stock-exchange calendar.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from functools import cache
from zoneinfo import ZoneInfo

import holidays

from mats.core.time import NEW_YORK, at_local, ensure_utc


@cache
def _federal_holidays(year: int) -> frozenset[date]:
    return frozenset(holidays.country_holidays("US", years=year))


def is_federal_business_day(day: date) -> bool:
    """Return True on weekdays that are not US federal holidays."""
    return day.weekday() < 5 and day not in _federal_holidays(day.year)


def next_federal_business_day(day: date) -> date:
    """Return the first federal business day strictly after ``day``."""
    candidate = day + timedelta(days=1)
    while not is_federal_business_day(candidate):
        candidate += timedelta(days=1)
    return candidate


def bar_available_at(bar_end: datetime, latency: timedelta) -> datetime:
    """Return when a bar ending at ``bar_end`` is usable, given the feed's delivery latency.

    Raises:
        ValueError: Negative latency.
    """
    if latency < timedelta(0):
        raise ValueError("latency must be non-negative")
    return ensure_utc(bar_end) + latency


def end_of_day(day: date, tz: ZoneInfo = NEW_YORK) -> datetime:
    """Return the last microsecond of ``day`` in ``tz``, as UTC: the conservative default release time."""
    return at_local(day, time(23, 59, 59, 999999), tz)


@dataclass(frozen=True)
class ReleaseRule:
    """Time of day a series' new vintage becomes usable, on its vintage (publication) date.

    ``release_time=None`` means unknown: the value becomes usable at the end of the publication day.
    ``lag`` covers the delay between the official release and its appearance at our source (e.g. FRED).
    """

    release_time: time | None = None
    lag: timedelta = timedelta(0)
    tz: ZoneInfo = NEW_YORK

    def available_at(self, publication_date: date) -> datetime:
        """Return the usable instant for a vintage published on ``publication_date``."""
        if self.release_time is None:
            return end_of_day(publication_date, self.tz)
        return at_local(publication_date, self.release_time, self.tz) + self.lag


def cot_available_at(report_date: date) -> datetime:
    """CFTC Commitments of Traders: positions as of ``report_date`` (normally a Tuesday).

    Released Friday 15:30 ET of the same week. When a federal holiday falls between the report date and
    that Friday, the release moves to the next federal business day after Friday (conservative: the CFTC
    usually publishes the following Monday).

    Raises:
        ValueError: ``report_date`` falls on a weekend.
    """
    if report_date.weekday() > 4:
        raise ValueError(f"COT report dates fall on weekdays, got {report_date} ({report_date:%A})")
    friday = report_date + timedelta(days=4 - report_date.weekday())
    window = [report_date + timedelta(days=i) for i in range(1, (friday - report_date).days + 1)]
    release_day = friday
    if any(not is_federal_business_day(d) for d in window):
        release_day = next_federal_business_day(friday)
    return at_local(release_day, time(15, 30), NEW_YORK)


def eia_wpsr_available_at(week_ending: date) -> datetime:
    """EIA Weekly Petroleum Status Report for the week ending ``week_ending`` (a Friday).

    Released Wednesday 10:30 ET the following week. A federal holiday on Monday to Wednesday of the
    release week delays it; the rule then uses Thursday 12:00 ET (EIA typically releases Thursday at
    11:00 or 12:00 ET), moving further if Thursday is also a holiday.

    Raises:
        ValueError: ``week_ending`` is not a Friday.
    """
    if week_ending.weekday() != 4:
        raise ValueError(f"WPSR weeks end on Fridays, got {week_ending} ({week_ending:%A})")
    wednesday = week_ending + timedelta(days=5)
    release_week = [wednesday - timedelta(days=2), wednesday - timedelta(days=1), wednesday]
    if all(is_federal_business_day(d) for d in release_week):
        return at_local(wednesday, time(10, 30), NEW_YORK)
    release_day = wednesday + timedelta(days=1)
    while not is_federal_business_day(release_day):
        release_day += timedelta(days=1)
    return at_local(release_day, time(12, 0), NEW_YORK)


def weekly_wednesday_release(observation: date) -> datetime:
    """Conservative availability for daily data that EIA publishes on a weekly schedule (spot and
    NYMEX futures prices): 17:00 ET on the Wednesday after the observation's Saturday-to-Friday week,
    moved to the next federal business day when that Wednesday is a holiday."""
    friday = observation + timedelta(days=(4 - observation.weekday()) % 7)
    release_day = friday + timedelta(days=5)
    if not is_federal_business_day(release_day):
        release_day = next_federal_business_day(release_day)
    return at_local(release_day, time(17, 0), NEW_YORK)
