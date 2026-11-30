"""Identifiers for instruments and time series.

Instrument ids look like ``ETF:SPY``, ``FX:EUR_USD``, ``CRYPTO:BTC_USD``, ``FUT:CL``. Series ids name
non-price observations: ``FRED:DGS10``, ``EIA:WCESTUS1``, ``COT:067651:NONCOMM_NET``,
``FUNDING:BINANCE:BTC/USDT:USDT``. Both are validated at construction so a typo fails loudly.
"""

from __future__ import annotations

import re
from typing import NewType

InstrumentId = NewType("InstrumentId", str)
SeriesId = NewType("SeriesId", str)

_INSTRUMENT = re.compile(r"^[A-Z]+:[A-Z0-9][A-Z0-9._-]*$")
_SERIES = re.compile(r"^[A-Z0-9_]+(:[A-Za-z0-9._/\-]+)+$")


def instrument_id(value: str) -> InstrumentId:
    """Validate and return an instrument id.

    Raises:
        ValueError: ``value`` is not ``PREFIX:SYMBOL`` in upper case.
    """
    if not _INSTRUMENT.match(value):
        raise ValueError(f"invalid instrument id {value!r}; expected e.g. 'ETF:SPY' or 'FX:EUR_USD'")
    return InstrumentId(value)


def series_id(value: str) -> SeriesId:
    """Validate and return a series id.

    Raises:
        ValueError: ``value`` is not ``SOURCE:PART[:PART...]``.
    """
    if not _SERIES.match(value):
        raise ValueError(f"invalid series id {value!r}; expected e.g. 'FRED:DGS10'")
    return SeriesId(value)
