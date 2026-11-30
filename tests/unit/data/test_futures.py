from __future__ import annotations

from datetime import UTC, date, datetime

import polars as pl
import pytest

from mats.core.errors import DataError
from mats.core.time import NEW_YORK
from mats.data.calendars import get_calendar
from mats.data.futures import (
    build_continuous,
    calendar_roll_schedule,
    cl_contracts,
    cl_last_trade_date,
    positional_to_contracts,
)

CME = get_calendar("CME_ENERGY")


def session_date(ts: datetime) -> date:
    return ts.astimezone(NEW_YORK).date()


@pytest.mark.parametrize(
    ("year", "month", "expected"),
    [
        (2020, 5, date(2020, 4, 21)),  # CLK20: 25 April is a Saturday -> 4 business days before
        (2020, 6, date(2020, 5, 19)),  # CLM20: 25 May is Memorial Day -> 4 business days before
        (2020, 7, date(2020, 6, 22)),  # CLN20: 25 June is a Thursday -> 3 business days before
    ],
)
def test_cl_last_trade_dates(year: int, month: int, expected: date) -> None:
    assert cl_last_trade_date(year, month, CME.is_session) == expected


def test_contract_codes_and_order() -> None:
    contracts = cl_contracts((2026, 11), (2027, 2), CME.is_session)
    assert [c.code for c in contracts] == ["CLX26", "CLZ26", "CLF27", "CLG27"]
    assert contracts == sorted(contracts)


def test_calendar_roll_schedule() -> None:
    contracts = cl_contracts((2020, 5), (2020, 7), CME.is_session)
    rolls = calendar_roll_schedule(contracts, days_before_expiry=5, is_business_day=CME.is_session)
    assert rolls[0].from_contract == "CLK20"
    assert rolls[0].to_contract == "CLM20"
    assert rolls[0].roll_date == date(2020, 4, 14)  # 5 business days before 21 April
    assert rolls[0].decided_at == date(2020, 4, 13)


def _positional(rows: list[tuple[date, float, float]]) -> pl.DataFrame:
    times = [CME.session_close(d) for d, _, _ in rows]
    return pl.DataFrame(
        {
            "event_time": times,
            "available_at": times,
            "c1": [c1 for _, c1, _ in rows],
            "c2": [c2 for _, _, c2 in rows],
        }
    )


def test_positional_series_map_to_contracts_across_expiry() -> None:
    contracts = cl_contracts((2020, 5), (2020, 7), CME.is_session)
    frame = _positional([(date(2020, 4, 21), 10.0, 20.0), (date(2020, 4, 22), 21.0, 25.0)])
    mapped = positional_to_contracts(frame, contracts, session_date)
    assert mapped.select("contract", "price").rows() == [
        ("CLK20", 10.0),
        ("CLM20", 20.0),
        ("CLM20", 21.0),  # the day after CLK20 expired, position 1 is June
        ("CLN20", 25.0),
    ]


def test_roll_in_contango_creates_no_return() -> None:
    contracts = cl_contracts((2026, 1), (2026, 2), CME.is_session)
    days = CME.sessions(date(2025, 12, 10), date(2025, 12, 17))
    frame = _positional([(d, 50.0, 52.0) for d in days])  # flat prices, steady contango
    rolls = calendar_roll_schedule(contracts, days_before_expiry=3, is_business_day=CME.is_session)
    continuous = build_continuous(
        positional_to_contracts(frame, contracts, session_date), rolls, session_date
    )
    assert continuous["rolled"].sum() == 1
    assert continuous["ret"].drop_nulls().to_list() == pytest.approx([0.0] * (len(days) - 1))
    assert continuous["adj"].to_list() == pytest.approx([52.0] * len(days))  # anchored at the held contract


def test_returns_follow_the_held_contract() -> None:
    contracts = cl_contracts((2026, 1), (2026, 2), CME.is_session)
    days = CME.sessions(date(2025, 12, 10), date(2025, 12, 16))  # roll after the 3rd day
    prices = [(days[0], 50.0, 52.0), (days[1], 51.0, 53.0), (days[2], 50.5, 52.5), (days[3], 49.0, 54.0)]
    rolls = calendar_roll_schedule(contracts, days_before_expiry=3, is_business_day=CME.is_session)
    rolls = [r for r in rolls if r.roll_date == days[2]] or rolls
    continuous = build_continuous(
        positional_to_contracts(_positional(prices), contracts, session_date),
        [r.__class__(days[2], r.from_contract, r.to_contract, days[1]) for r in rolls[:1]],
        session_date,
    )
    rets = continuous["ret"].to_list()
    assert rets[1] == pytest.approx(51.0 / 50.0 - 1)  # front
    assert rets[2] == pytest.approx(50.5 / 51.0 - 1)  # still front on the roll day
    assert rets[3] == pytest.approx(54.0 / 52.5 - 1)  # second contract after the roll
    assert continuous["held"].to_list() == ["CLF26", "CLF26", "CLF26", "CLG26"]


def test_april_2020_negative_price_requires_early_roll_or_difference() -> None:
    contracts = cl_contracts((2020, 5), (2020, 6), CME.is_session)
    prices = [(date(2020, 4, 17), 18.27, 25.03), (date(2020, 4, 20), -37.63, 20.43)]
    mapped = positional_to_contracts(_positional(prices), contracts, session_date)
    at_expiry = calendar_roll_schedule(contracts, days_before_expiry=0, is_business_day=CME.is_session)
    with pytest.raises(DataError, match="positive prices"):
        build_continuous(mapped, at_expiry, session_date)
    diff = build_continuous(mapped, at_expiry, session_date, method="difference")
    assert diff["raw"].to_list() == [18.27, -37.63]
    early = calendar_roll_schedule(contracts, days_before_expiry=5, is_business_day=CME.is_session)
    rolled_early = build_continuous(
        positional_to_contracts(_positional(prices), contracts, session_date), early, session_date
    )
    assert rolled_early["held"].to_list() == ["CLM20", "CLM20"]  # June contract, positive prices


def test_missing_prices_fail_loudly() -> None:
    contracts = cl_contracts((2026, 1), (2026, 2), CME.is_session)
    with pytest.raises(DataError, match="no prices"):
        build_continuous(
            pl.DataFrame(
                schema={"event_time": pl.Datetime("us", "UTC"), "contract": pl.String, "price": pl.Float64}
            ),
            [],
            session_date,
        )
    frame = _positional([(date(2027, 3, 1), 1.0, 2.0)])
    with pytest.raises(DataError, match="no contract schedule covers"):
        positional_to_contracts(frame, contracts, session_date)
    _ = datetime(2026, 1, 1, tzinfo=UTC)
