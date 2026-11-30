from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import ClassVar

import polars as pl
import pytest

from mats.core.enums import BarInterval
from mats.core.errors import ConfigError, DataError
from mats.data.calendars import DecisionSchedule, align_to_decisions, get_calendar
from mats.data.calendars.base import expected_bar_ends, last_close_at_or_before, previous_session


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)  # type: ignore[misc]


class TestUsEquities:
    cal = get_calendar("XNYS")

    def test_holidays_and_sessions(self) -> None:
        assert not self.cal.is_session(date(2026, 11, 26))  # Thanksgiving
        assert not self.cal.is_session(date(2026, 7, 3))  # Independence Day observed
        assert not self.cal.is_session(date(2026, 6, 19))  # Juneteenth
        assert not self.cal.is_session(date(2026, 4, 3))  # Good Friday
        assert self.cal.is_session(date(2026, 11, 27))

    def test_close_follows_daylight_saving_and_early_closes(self) -> None:
        assert self.cal.session_close(date(2026, 1, 5)) == utc(2026, 1, 5, 21, 0)  # 16:00 EST
        assert self.cal.session_close(date(2026, 7, 6)) == utc(2026, 7, 6, 20, 0)  # 16:00 EDT
        assert self.cal.session_close(date(2026, 11, 27)) == utc(2026, 11, 27, 18, 0)  # 13:00 half day

    def test_out_of_range_dates_fail_loudly(self) -> None:
        with pytest.raises(ConfigError, match="XNYS calendar covers"):
            self.cal.is_session(date(1980, 1, 2))

    def test_is_open(self) -> None:
        assert self.cal.is_open(utc(2026, 7, 6, 14, 0))  # 10:00 EDT
        assert not self.cal.is_open(utc(2026, 7, 6, 20, 0))  # exactly at the close
        assert not self.cal.is_open(utc(2026, 7, 4, 15, 0))  # Saturday


class TestFx:
    cal = get_calendar("FX24X5")

    def test_week_boundaries_in_both_dst_regimes(self) -> None:
        # Monday 2026-07-06 opens Sunday 17:00 EDT (21:00 UTC); Monday 2026-01-05 opens 22:00 UTC.
        assert self.cal.session_open(date(2026, 7, 6)) == utc(2026, 7, 5, 21, 0)
        assert self.cal.session_open(date(2026, 1, 5)) == utc(2026, 1, 4, 22, 0)
        assert self.cal.session_close(date(2026, 7, 10)) == utc(2026, 7, 10, 21, 0)

    def test_weekend_and_holiday_closure(self) -> None:
        assert not self.cal.is_session(date(2026, 7, 11))
        assert not self.cal.is_session(date(2026, 12, 25))
        assert self.cal.is_open(utc(2026, 7, 5, 21, 0))  # Sunday 17:00 EDT
        assert not self.cal.is_open(utc(2026, 7, 5, 20, 59))
        assert not self.cal.is_open(utc(2026, 7, 10, 21, 0))  # Friday 17:00 EDT
        assert not self.cal.is_open(utc(2026, 12, 24, 23, 0))  # rolls into 25 December

    def test_us_eu_dst_mismatch_week_uses_new_york(self) -> None:
        # 2026-03-09..13: US already on EDT, Europe still on standard time. The day boundary stays 17:00 NY.
        assert self.cal.session_close(date(2026, 3, 10)) == utc(2026, 3, 10, 21, 0)

    def test_hourly_bars_expected_across_a_weekend(self) -> None:
        ends = expected_bar_ends(self.cal, utc(2026, 7, 10, 19, 0), utc(2026, 7, 5 + 8, 0, 0), BarInterval.H1)
        # Friday 20:00 and 21:00 UTC, then nothing until Sunday 22:00 UTC (first bar 21:00-22:00).
        assert ends[:2] == [utc(2026, 7, 10, 20, 0), utc(2026, 7, 10, 21, 0)]
        assert ends[2] == utc(2026, 7, 12, 22, 0)

    def test_last_close_on_saturday_is_friday(self) -> None:
        assert last_close_at_or_before(self.cal, utc(2026, 7, 11, 12, 0)) == utc(2026, 7, 10, 21, 0)


class TestCrypto:
    cal = get_calendar("CRYPTO24X7")

    def test_daily_session_is_the_utc_day(self) -> None:
        assert self.cal.session_close(date(2026, 7, 11)) == utc(2026, 7, 12)
        assert self.cal.is_open(utc(2026, 7, 11, 3, 0))

    def test_hourly_bars_every_hour(self) -> None:
        assert len(expected_bar_ends(self.cal, utc(2026, 7, 11), utc(2026, 7, 12), BarInterval.H1)) == 24


class TestCmeEnergy:
    cal = get_calendar("CME_ENERGY")

    def test_settlement_time_and_holidays(self) -> None:
        assert self.cal.session_close(date(2026, 1, 6)) == utc(2026, 1, 6, 19, 30)  # 14:30 EST
        assert not self.cal.is_session(date(2026, 11, 26))  # abbreviated Globex session, no settlement

    def test_globex_hours(self) -> None:
        assert not self.cal.is_open(utc(2026, 7, 6, 21, 30))  # 17:30 EDT maintenance break
        assert self.cal.is_open(utc(2026, 7, 5, 22, 30))  # Sunday 18:30 EDT
        assert not self.cal.is_open(utc(2026, 7, 4, 12, 0))  # Saturday


def test_daily_expected_bars_skip_holidays() -> None:
    cal = get_calendar("XNYS")
    ends = expected_bar_ends(cal, utc(2026, 11, 23), utc(2026, 11, 28), BarInterval.D1)
    expected = [date(2026, 11, 23), date(2026, 11, 24), date(2026, 11, 25), date(2026, 11, 27)]
    assert [e.date() for e in ends] == expected


def test_previous_session_skips_weekend_and_holiday() -> None:
    assert previous_session(get_calendar("XNYS"), date(2026, 11, 30)) == date(2026, 11, 27)


def test_unknown_calendar() -> None:
    with pytest.raises(ConfigError, match="unknown calendar"):
        get_calendar("LSE")


class TestDecisionSchedule:
    schedule = DecisionSchedule()

    def test_times_skip_holidays_and_follow_dst(self) -> None:
        times = self.schedule.times(date(2026, 11, 25), date(2026, 11, 30))
        assert times == [utc(2026, 11, 25, 21, 30), utc(2026, 11, 27, 21, 30), utc(2026, 11, 30, 21, 30)]
        assert self.schedule.at(date(2026, 7, 6)) == utc(2026, 7, 6, 20, 30)

    def test_latest_decision_on_a_saturday_is_friday(self) -> None:
        assert self.schedule.latest_at_or_before(utc(2026, 7, 11, 12, 0)) == utc(2026, 7, 10, 20, 30)

    def test_at_rejects_non_sessions(self) -> None:
        with pytest.raises(ValueError, match="not a XNYS session"):
            self.schedule.at(date(2026, 7, 4))


def _hourly_bars(start: datetime, hours: int, latency: timedelta) -> pl.DataFrame:
    ends = [start + timedelta(hours=h + 1) for h in range(hours)]
    return pl.DataFrame(
        {
            "event_time": ends,
            "available_at": [e + latency for e in ends],
            "open": [float(h) for h in range(hours)],
            "high": [float(h) + 0.5 for h in range(hours)],
            "low": [float(h) - 0.5 for h in range(hours)],
            "close": [float(h) + 0.25 for h in range(hours)],
            "volume": [1.0] * hours,
        }
    ).with_columns(pl.col("event_time", "available_at").dt.replace_time_zone("UTC"))


class TestAlignToDecisions:
    decisions: ClassVar[list[datetime]] = [
        utc(2026, 7, 6, 20, 30),
        utc(2026, 7, 7, 20, 30),
        utc(2026, 7, 8, 20, 30),
    ]

    def test_assigns_by_availability_not_event_time(self) -> None:
        bars = _hourly_bars(utc(2026, 7, 6, 18, 0), 30, latency=timedelta(minutes=31))
        out = align_to_decisions(bars, self.decisions)
        # The bar ending 20:00 on 7 July arrives at 20:31, after that day's 20:30 decision.
        first = out.row(0, named=True)
        assert first["event_time"] == self.decisions[1]
        assert first["last_bar_end"] == utc(2026, 7, 7, 19, 0)
        assert first["n_bars"] == 24
        assert out["available_at"].to_list() == out["event_time"].to_list()

    def test_ohlcv_aggregation(self) -> None:
        bars = _hourly_bars(utc(2026, 7, 6, 20, 0), 24, latency=timedelta(minutes=1))
        row = align_to_decisions(bars, self.decisions).row(0, named=True)
        # Bars ending 21:00 (6 July) .. 20:00 (7 July) arrive inside the window (20:30, 20:30].
        assert row["open"] == 0.0
        assert row["close"] == 23.25
        assert row["high"] == 23.5
        assert row["low"] == -0.5
        assert row["volume"] == 24.0

    def test_rejects_bars_available_before_they_end(self) -> None:
        bars = _hourly_bars(utc(2026, 7, 6, 20, 0), 3, latency=timedelta(minutes=-5))
        with pytest.raises(DataError, match="available before it ends"):
            align_to_decisions(bars, self.decisions)

    def test_empty_and_degenerate_inputs(self) -> None:
        bars = _hourly_bars(utc(2026, 7, 6, 20, 0), 3, latency=timedelta(minutes=1))
        assert align_to_decisions(bars, self.decisions[:1]).is_empty()
        assert align_to_decisions(bars.clear(), self.decisions).is_empty()
        with pytest.raises(DataError, match="strictly increasing"):
            align_to_decisions(bars, list(reversed(self.decisions)))
