"""Session calendars for every asset class, plus the daily decision schedule.

Use :func:`get_calendar` with one of ``XNYS`` (US equities and ETFs), ``FX24X5`` (FX, 17:00 New York
day boundary), ``CRYPTO24X7`` (crypto, 00:00 UTC day boundary), or ``CME_ENERGY`` (NYMEX energy
settlement days).
"""

from mats.data.calendars.base import SessionCalendar
from mats.data.calendars.registry import get_calendar
from mats.data.calendars.snapshot import DecisionSchedule, align_to_decisions

__all__ = ["DecisionSchedule", "SessionCalendar", "align_to_decisions", "get_calendar"]
