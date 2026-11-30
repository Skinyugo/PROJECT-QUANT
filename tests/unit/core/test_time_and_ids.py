from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta, timezone

import pytest

from mats.core.clock import FixedClock
from mats.core.enums import BarInterval
from mats.core.errors import NaiveDatetimeError
from mats.core.ids import instrument_id, series_id
from mats.core.time import NAIROBI, NEW_YORK, at_local, ensure_utc, floor_to, local_date, parse_utc


def test_ensure_utc_rejects_naive_datetimes() -> None:
    with pytest.raises(NaiveDatetimeError):
        ensure_utc(datetime(2024, 1, 2, 9, 30))  # noqa: DTZ001 - the point of the test


def test_ensure_utc_converts_other_zones() -> None:
    eat = datetime(2024, 1, 2, 3, 0, tzinfo=timezone(timedelta(hours=3)))
    assert ensure_utc(eat) == datetime(2024, 1, 2, 0, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2024-01-02T00:00:00Z", datetime(2024, 1, 2, tzinfo=UTC)),
        ("2024-01-02T00:00:00.000000000Z", datetime(2024, 1, 2, tzinfo=UTC)),
        ("2024-01-02T09:30:00-05:00", datetime(2024, 1, 2, 14, 30, tzinfo=UTC)),
        ("2024-01-02 09:30:00.123456789+0300", datetime(2024, 1, 2, 6, 30, 0, 123456, tzinfo=UTC)),
    ],
)
def test_parse_utc(text: str, expected: datetime) -> None:
    assert parse_utc(text) == expected


def test_parse_utc_truncates_never_rounds_up() -> None:
    assert parse_utc("2024-01-02T00:00:00.9999999Z").microsecond == 999999


@pytest.mark.parametrize("text", ["2024-01-02T00:00:00", "2024-01-02", "yesterday"])
def test_parse_utc_requires_offset(text: str) -> None:
    with pytest.raises(NaiveDatetimeError):
        parse_utc(text)


def test_at_local_follows_us_daylight_saving() -> None:
    # 2026-03-08 is the US spring-forward Sunday: 16:30 ET is 21:30 UTC before and 20:30 UTC after.
    assert at_local(date(2026, 3, 6), time(16, 30), NEW_YORK) == datetime(2026, 3, 6, 21, 30, tzinfo=UTC)
    assert at_local(date(2026, 3, 9), time(16, 30), NEW_YORK) == datetime(2026, 3, 9, 20, 30, tzinfo=UTC)


def test_decision_time_in_nairobi_crosses_midnight_seasonally() -> None:
    winter = at_local(date(2026, 1, 15), time(16, 30), NEW_YORK)
    summer = at_local(date(2026, 7, 15), time(16, 30), NEW_YORK)
    assert winter.astimezone(NAIROBI).time() == time(0, 30)
    assert local_date(winter, NAIROBI) == date(2026, 1, 16)
    assert summer.astimezone(NAIROBI).time() == time(23, 30)


def test_floor_to_hour_grid() -> None:
    ts = datetime(2024, 5, 1, 13, 59, 59, tzinfo=UTC)
    assert floor_to(ts, timedelta(hours=1)) == datetime(2024, 5, 1, 13, tzinfo=UTC)


def test_fixed_clock_is_monotonic() -> None:
    clock = FixedClock(datetime(2024, 1, 1, tzinfo=UTC))
    clock.advance(timedelta(hours=1))
    assert clock.now() == datetime(2024, 1, 1, 1, tzinfo=UTC)
    with pytest.raises(ValueError, match="backwards"):
        clock.set(datetime(2023, 12, 31, tzinfo=UTC))


def test_bar_interval_duration() -> None:
    assert BarInterval.H1.duration == timedelta(hours=1)
    assert not BarInterval.D1.is_intraday
    with pytest.raises(ValueError, match="session calendar"):
        _ = BarInterval.D1.duration


@pytest.mark.parametrize("value", ["ETF:SPY", "FX:EUR_USD", "CRYPTO:BTC_USD", "FUT:CL"])
def test_valid_instrument_ids(value: str) -> None:
    assert instrument_id(value) == value


@pytest.mark.parametrize("value", ["SPY", "etf:spy", "ETF:", ":SPY", "ETF:SP Y"])
def test_invalid_instrument_ids(value: str) -> None:
    with pytest.raises(ValueError, match="invalid instrument id"):
        instrument_id(value)


@pytest.mark.parametrize(
    "value", ["FRED:DGS10", "COT:067651:NONCOMM_NET", "FUNDING:BINANCE:BTC/USDT:USDT", "EIA:RCLC1"]
)
def test_valid_series_ids(value: str) -> None:
    assert series_id(value) == value


@pytest.mark.parametrize("value", ["DGS10", "fred:DGS10", "FRED:", "FRED:a b"])
def test_invalid_series_ids(value: str) -> None:
    with pytest.raises(ValueError, match="invalid series id"):
        series_id(value)
