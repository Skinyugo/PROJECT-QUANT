from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta

import pytest

from mats.data.availability import (
    ReleaseRule,
    bar_available_at,
    cot_available_at,
    eia_wpsr_available_at,
    end_of_day,
    weekly_wednesday_release,
)


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)  # type: ignore[misc]


class TestCot:
    def test_normal_week_releases_friday_1530_et(self) -> None:
        assert cot_available_at(date(2026, 11, 17)) == utc(2026, 11, 20, 20, 30)

    def test_thanksgiving_week_moves_to_monday(self) -> None:
        assert cot_available_at(date(2026, 11, 24)) == utc(2026, 11, 30, 20, 30)

    def test_summer_time_offset(self) -> None:
        assert cot_available_at(date(2026, 7, 14)) == utc(2026, 7, 17, 19, 30)

    def test_weekend_report_date_rejected(self) -> None:
        with pytest.raises(ValueError, match="weekdays"):
            cot_available_at(date(2026, 11, 21))

    def test_never_before_the_report_date_closes(self) -> None:
        for offset in range(0, 400, 7):
            report = date(2025, 1, 7) + timedelta(days=offset)
            assert cot_available_at(report) > datetime.combine(report, time(23, 59), tzinfo=UTC)


class TestEiaWpsr:
    def test_normal_week_wednesday_1030_et(self) -> None:
        assert eia_wpsr_available_at(date(2026, 11, 20)) == utc(2026, 11, 25, 15, 30)

    def test_monday_holiday_moves_to_thursday_noon(self) -> None:
        assert eia_wpsr_available_at(date(2026, 1, 16)) == utc(2026, 1, 22, 17, 0)  # MLK Day
        assert eia_wpsr_available_at(date(2026, 5, 22)) == utc(2026, 5, 28, 16, 0)  # Memorial Day (EDT)

    def test_week_must_end_on_friday(self) -> None:
        with pytest.raises(ValueError, match="Fridays"):
            eia_wpsr_available_at(date(2026, 11, 19))


def test_weekly_wednesday_release_for_daily_prices() -> None:
    assert weekly_wednesday_release(date(2026, 11, 16)) == utc(2026, 11, 25, 22, 0)
    assert weekly_wednesday_release(date(2026, 11, 20)) == utc(2026, 11, 25, 22, 0)
    assert weekly_wednesday_release(date(2026, 11, 21)) == utc(2026, 12, 2, 22, 0)  # Saturday -> next week


def test_release_rule_known_time_and_conservative_default() -> None:
    cpi = ReleaseRule(release_time=time(8, 30), lag=timedelta(hours=1))
    assert cpi.available_at(date(2026, 11, 13)) == utc(2026, 11, 13, 14, 30)
    unknown = ReleaseRule()
    assert unknown.available_at(date(2026, 11, 13)) == end_of_day(date(2026, 11, 13))
    assert end_of_day(date(2026, 11, 13)) == utc(2026, 11, 14, 4, 59, 59, 999999)


def test_bar_latency() -> None:
    assert bar_available_at(utc(2026, 1, 5, 21), timedelta(minutes=20)) == utc(2026, 1, 5, 21, 20)
    with pytest.raises(ValueError, match="non-negative"):
        bar_available_at(utc(2026, 1, 5, 21), timedelta(minutes=-1))
