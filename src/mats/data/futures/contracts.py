"""Futures contract identities and the NYMEX WTI (CL/MCL) expiry rule."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta

MONTH_CODES = "FGHJKMNQUVXZ"  # January .. December


@dataclass(frozen=True, order=True)
class FuturesContract:
    """One delivery month of a futures root, ordered by last trade date."""

    last_trade_date: date
    root: str
    year: int
    month: int

    @property
    def code(self) -> str:
        """Exchange-style code, e.g. ``CLF27`` for January 2027."""
        return f"{self.root}{MONTH_CODES[self.month - 1]}{self.year % 100:02d}"


def cl_last_trade_date(year: int, month: int, is_business_day: Callable[[date], bool]) -> date:
    """Last trade date of the CL (and MCL) contract for delivery month ``year``-``month``.

    NYMEX rule: trading terminates 3 business days before the 25th calendar day of the month preceding the
    delivery month; if the 25th is not a business day, 4 business days before it.

    Args:
        year: Delivery year.
        month: Delivery month (1-12).
        is_business_day: Exchange business-day predicate (use the ``CME_ENERGY`` calendar).

    Returns:
        The last trade date.
    """
    if not 1 <= month <= 12:
        raise ValueError(f"month must be 1..12, got {month}")
    prior_year, prior_month = (year, month - 1) if month > 1 else (year - 1, 12)
    anchor = date(prior_year, prior_month, 25)
    needed = 3 if is_business_day(anchor) else 4
    day = anchor
    counted = 0
    while counted < needed:
        day -= timedelta(days=1)
        if is_business_day(day):
            counted += 1
    return day


def cl_contracts(
    first: tuple[int, int], last: tuple[int, int], is_business_day: Callable[[date], bool], root: str = "CL"
) -> list[FuturesContract]:
    """Return consecutive monthly contracts from ``first`` to ``last`` (``(year, month)``, inclusive)."""
    contracts: list[FuturesContract] = []
    year, month = first
    while (year, month) <= last:
        contracts.append(FuturesContract(cl_last_trade_date(year, month, is_business_day), root, year, month))
        year, month = (year, month + 1) if month < 12 else (year + 1, 1)
    return contracts
