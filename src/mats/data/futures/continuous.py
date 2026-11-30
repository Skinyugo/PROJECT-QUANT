"""Continuous futures series built from contract prices and an explicit roll schedule.

The held contract earns its own daily return; on a roll date the position moves to the next contract at
that day's settlement, so the roll itself creates no return. Back-adjustment (ratio by default) anchors the
series at the latest raw price of the held contract and rescales history so that every daily return equals
the held contract's return. Back-adjusted levels depend on the anchor date, so they are recomputed as of
each ``t`` rather than stored.

Free data (EIA) only provides *positional* series (front, second, ...). :func:`positional_to_contracts`
maps them back to actual contracts using the expiry schedule.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from itertools import pairwise
from typing import Literal

import polars as pl

from mats.core.errors import DataError
from mats.data.futures.contracts import FuturesContract

UTC_DATETIME = pl.Datetime("us", "UTC")


@dataclass(frozen=True)
class RollEvent:
    """Move from ``from_contract`` to ``to_contract`` at the settlement of ``roll_date``."""

    roll_date: date
    from_contract: str
    to_contract: str
    decided_at: date  # last session whose data the decision may use (calendar rules use none)


def calendar_roll_schedule(
    contracts: Sequence[FuturesContract],
    days_before_expiry: int,
    is_business_day: Callable[[date], bool],
) -> list[RollEvent]:
    """Roll each contract ``days_before_expiry`` business days before its last trade date.

    A calendar rule uses no market data, so it is known in advance; ``decided_at`` records the business day
    before the roll for uniformity with data-driven rules.
    """
    if days_before_expiry < 0:
        raise ValueError("days_before_expiry must be non-negative")
    ordered = sorted(contracts)
    events: list[RollEvent] = []
    for current, following in pairwise(ordered):
        roll = current.last_trade_date
        moved = 0
        while moved < days_before_expiry:
            roll = date.fromordinal(roll.toordinal() - 1)
            if is_business_day(roll):
                moved += 1
        decided = date.fromordinal(roll.toordinal() - 1)
        while not is_business_day(decided):
            decided = date.fromordinal(decided.toordinal() - 1)
        events.append(RollEvent(roll, current.code, following.code, decided))
    return events


def positional_to_contracts(
    positional: pl.DataFrame,
    contracts: Sequence[FuturesContract],
    session_date: Callable[[datetime], date],
) -> pl.DataFrame:
    """Map positional prices (``c1`` front, ``c2`` second, ...) to the contracts they referred to.

    The front contract on session ``d`` is the first contract whose last trade date is on or after ``d``.

    Args:
        positional: Columns ``event_time``, ``available_at`` and any of ``c1``..``c4``.
        contracts: Contracts covering the window, any order.
        session_date: Maps a settlement ``event_time`` to its session date.

    Returns:
        Long frame ``event_time``, ``available_at``, ``contract``, ``price``.

    Raises:
        DataError: A session falls after the last supplied contract's expiry.
    """
    ordered = sorted(contracts)
    positions = [c for c in ("c1", "c2", "c3", "c4") if c in positional.columns]
    rows: list[tuple[datetime, datetime, str, float]] = []
    for record in positional.sort("event_time").iter_rows(named=True):
        day = session_date(record["event_time"])
        front_index = next((i for i, c in enumerate(ordered) if c.last_trade_date >= day), None)
        if front_index is None or front_index + len(positions) > len(ordered):
            raise DataError(f"no contract schedule covers positions {positions} on {day}")
        for offset, column in enumerate(positions):
            price = record[column]
            if price is not None:
                rows.append(
                    (record["event_time"], record["available_at"], ordered[front_index + offset].code, price)
                )
    return pl.DataFrame(
        rows,
        schema={
            "event_time": UTC_DATETIME,
            "available_at": UTC_DATETIME,
            "contract": pl.String,
            "price": pl.Float64,
        },
        orient="row",
    )


@dataclass
class _HeldPath:
    """Day-by-day record of the contract held and what it earned."""

    times: list[datetime] = field(default_factory=list)
    held: list[str] = field(default_factory=list)
    raw: list[float] = field(default_factory=list)
    ret: list[float | None] = field(default_factory=list)
    change: list[float | None] = field(default_factory=list)
    rolled: list[bool] = field(default_factory=list)


def _price(prices: dict[tuple[datetime, str], float], t: datetime, contract: str, role: str) -> float:
    try:
        return prices[(t, contract)]
    except KeyError:
        raise DataError(f"{role} {contract} has no price at {t.isoformat()}") from None


def _held_path(
    prices: dict[tuple[datetime, str], float],
    schedule: list[RollEvent],
    session_date: Callable[[datetime], date],
    method: Literal["ratio", "difference"],
) -> _HeldPath:
    times = sorted({t for t, _ in prices})
    first_day = session_date(times[0])
    # Held at the start: the target of the last roll before the first day, else the first roll's source.
    passed = [r for r in schedule if r.roll_date < first_day]
    held = passed[-1].to_contract if passed else schedule[0].from_contract
    roll_by_date = {r.roll_date: r for r in schedule}
    path = _HeldPath()
    previous: datetime | None = None
    for t in times:
        price = _price(prices, t, held, "held contract")
        if previous is None:
            path.ret.append(None)
            path.change.append(None)
        else:
            prior = _price(prices, previous, held, "held contract")
            if method == "ratio" and (prior <= 0 or price <= 0):
                raise DataError(
                    f"ratio adjustment needs positive prices; {held} traded at {prior} -> {price} "
                    f"on {t.isoformat()} (roll earlier or use method='difference')"
                )
            path.ret.append(price / prior - 1.0 if prior > 0 else None)
            path.change.append(price - prior)
        path.times.append(t)
        path.held.append(held)
        path.raw.append(price)
        event = roll_by_date.get(session_date(t))
        path.rolled.append(event is not None)
        if event is not None:
            if event.from_contract != held:
                raise DataError(
                    f"roll on {event.roll_date} is from {event.from_contract}, but {held} is held"
                )
            held = event.to_contract
            _price(prices, t, held, "roll target")
        previous = t
    return path


def _back_adjust(path: _HeldPath, method: Literal["ratio", "difference"]) -> list[float]:
    """Anchor at the last raw price and walk backwards so each step reproduces the held contract's move."""
    adjusted = [0.0] * len(path.times)
    adjusted[-1] = path.raw[-1]
    for i in range(len(path.times) - 1, 0, -1):
        step = path.ret[i] if method == "ratio" else path.change[i]
        if step is None:
            raise DataError(f"missing {method} step at {path.times[i].isoformat()}")
        adjusted[i - 1] = adjusted[i] / (1.0 + step) if method == "ratio" else adjusted[i] - step
    return adjusted


def build_continuous(
    contract_prices: pl.DataFrame,
    rolls: Sequence[RollEvent],
    session_date: Callable[[datetime], date],
    method: Literal["ratio", "difference"] = "ratio",
) -> pl.DataFrame:
    """Build a back-adjusted continuous series.

    Args:
        contract_prices: Long frame ``event_time``, ``contract``, ``price`` (as from
            :func:`positional_to_contracts`), already restricted to data available at the as-of time.
        rolls: Roll events in any order; events after the last date have no effect.
        session_date: Maps ``event_time`` to its session date (to compare with roll dates).
        method: ``ratio`` keeps percentage returns exact and needs positive prices; ``difference`` keeps
            price changes exact and works with negative prices.

    Returns:
        ``event_time``, ``held`` (contract earning that day's return), ``raw`` (held contract's price),
        ``ret`` (daily return of the held contract; null on the first day), ``adj`` (back-adjusted level),
        and ``rolled`` (True on roll dates).

    Raises:
        DataError: No prices or rolls, the held contract lacks a price on a needed day, or ``ratio`` meets a
            non-positive price.
    """
    if contract_prices.is_empty():
        raise DataError("build_continuous: no prices")
    schedule = sorted(rolls, key=lambda r: r.roll_date)
    if not schedule:
        raise DataError("build_continuous: an empty roll schedule cannot say which contract is held")
    prices: dict[tuple[datetime, str], float] = {
        (r["event_time"], r["contract"]): r["price"] for r in contract_prices.iter_rows(named=True)
    }
    path = _held_path(prices, schedule, session_date, method)
    return pl.DataFrame(
        {
            "event_time": path.times,
            "held": path.held,
            "raw": path.raw,
            "ret": path.ret,
            "adj": _back_adjust(path, method),
            "rolled": path.rolled,
        },
        schema={
            "event_time": UTC_DATETIME,
            "held": pl.String,
            "raw": pl.Float64,
            "ret": pl.Float64,
            "adj": pl.Float64,
            "rolled": pl.Boolean,
        },
    )
