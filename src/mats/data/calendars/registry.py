"""Calendar lookup by name; names are what instrument definitions reference."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache

from mats.core.errors import ConfigError
from mats.data.calendars.base import SessionCalendar
from mats.data.calendars.markets import CmeEnergyCalendar, CryptoCalendar, FxCalendar, UsEquityCalendar

_FACTORIES: dict[str, Callable[[], SessionCalendar]] = {
    "XNYS": UsEquityCalendar,
    "FX24X5": FxCalendar,
    "CRYPTO24X7": CryptoCalendar,
    "CME_ENERGY": CmeEnergyCalendar,
}

CALENDAR_NAMES = frozenset(_FACTORIES)


@cache
def get_calendar(name: str) -> SessionCalendar:
    """Return the shared calendar instance for ``name``.

    Raises:
        ConfigError: Unknown calendar name.
    """
    try:
        factory = _FACTORIES[name]
    except KeyError:
        raise ConfigError(f"unknown calendar {name!r}; known: {sorted(_FACTORIES)}") from None
    return factory()
