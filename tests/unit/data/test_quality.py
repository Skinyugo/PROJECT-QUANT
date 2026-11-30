from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl

from mats.core.enums import BarInterval
from mats.data.calendars import get_calendar
from mats.data.flags import QualityFlag
from mats.data.quality import (
    check_cross_source,
    check_gaps,
    check_non_positive,
    check_ohlc,
    check_outliers,
    check_stale,
    run_bar_checks,
)
from mats.data.store import MemoryStore

XNYS = get_calendar("XNYS")
NOW = datetime(2026, 11, 30, 23, 0, tzinfo=UTC)
LATENCY = timedelta(minutes=20)


def daily(closes: list[float], sessions: list[date] | None = None, **overrides: list[float]) -> pl.DataFrame:
    days = sessions or XNYS.sessions(date(2026, 1, 2), date(2026, 12, 31))[: len(closes)]
    ends = [XNYS.session_close(d) for d in days]
    frame = {
        "instrument_id": ["ETF:SPY"] * len(ends),
        "interval": ["1d"] * len(ends),
        "source": ["alpaca"] * len(ends),
        "event_time": ends,
        "available_at": [e + LATENCY for e in ends],
        "open": closes,
        "high": [c * 1.01 for c in closes],
        "low": [c * 0.99 for c in closes],
        "close": closes,
    }
    frame.update(overrides)
    return pl.DataFrame(frame)


def test_ohlc_inconsistency_is_an_error() -> None:
    bars = daily([100.0, 101.0], high=[101.0, 100.5])  # second high below its close
    events = check_ohlc(bars, "ETF:SPY", NOW)
    assert len(events) == 1
    assert events[0].severity == "error"
    assert events[0].flag is QualityFlag.OHLC_INCONSISTENT


def test_non_positive_prices() -> None:
    bars = daily([100.0, -5.0, 0.0], low=[99.0, -6.0, 0.0], high=[101.0, -4.0, 0.0])
    assert len(check_non_positive(bars, "ETF:SPY", NOW)) == 2
    assert len(check_non_positive(bars, "FUT:CL", NOW, allow_negative=True)) == 1  # only the zero close


def test_gaps_follow_the_calendar() -> None:
    sessions = XNYS.sessions(date(2026, 11, 2), date(2026, 11, 13))
    bars = daily([100.0] * (len(sessions) - 1), sessions=[s for s in sessions if s != date(2026, 11, 10)])
    start = XNYS.session_close(date(2026, 10, 30))
    events = check_gaps(
        bars,
        "ETF:SPY",
        XNYS,
        BarInterval.D1,
        start=start,
        end=XNYS.session_close(sessions[-1]),
        detected_at=NOW,
    )
    assert [e.event_time for e in events] == [XNYS.session_close(date(2026, 11, 10))]


def test_stale_respects_latency_weekends_and_holidays() -> None:
    monday_close = XNYS.session_close(date(2026, 11, 23))
    tuesday_1630 = datetime(2026, 11, 24, 21, 30, tzinfo=UTC)
    tuesday_1615 = datetime(2026, 11, 24, 21, 15, tzinfo=UTC)
    assert (
        check_stale(monday_close, "ETF:SPY", XNYS, BarInterval.D1, tuesday_1630, latency=LATENCY) is not None
    )
    assert check_stale(monday_close, "ETF:SPY", XNYS, BarInterval.D1, tuesday_1615, latency=LATENCY) is None
    wednesday_close = XNYS.session_close(date(2026, 11, 25))
    thanksgiving_evening = datetime(2026, 11, 26, 23, 0, tzinfo=UTC)
    assert (
        check_stale(wednesday_close, "ETF:SPY", XNYS, BarInterval.D1, thanksgiving_evening, latency=LATENCY)
        is None
    )
    no_data = check_stale(None, "ETF:SPY", XNYS, BarInterval.D1, NOW, latency=LATENCY)
    assert no_data is not None
    assert no_data.detail["reason"] == "no data"


def _random_walk(n: int, seed: int = 7) -> list[float]:
    rng = np.random.default_rng(seed)
    return list(100 * np.exp(np.cumsum(rng.normal(0, 0.01, n))))


def test_outlier_detection_is_causal() -> None:
    closes = _random_walk(120)
    closes[80:] = [c * 1.25 for c in closes[80:]]  # a 25% jump at bar 80
    events = check_outliers(daily(closes), "ETF:SPY", NOW)
    assert [e.event_time for e in events] == [daily(closes)["event_time"][80]]
    assert events[0].severity == "warning"
    # Appending a later spike never changes the verdict about earlier bars.
    extended = [*closes, closes[-1] * 0.6]
    earlier = [
        e for e in check_outliers(daily(extended), "ETF:SPY", NOW) if e.event_time <= events[0].event_time
    ]
    assert [e.event_time for e in earlier] == [events[0].event_time]


def test_cross_source_mismatch() -> None:
    a = daily([100.0, 101.0, 102.0])
    b = daily([100.01, 101.0, 103.0])
    events = check_cross_source(a, b, "ETF:SPY", NOW, tolerance_bps=10)
    assert len(events) == 1
    assert round(float(events[0].detail["diff_bps"]), 1) == 98.0  # type: ignore[arg-type]


def test_monitor_end_to_end() -> None:
    sessions = XNYS.sessions(date(2026, 8, 3), date(2026, 11, 27))
    store = MemoryStore()
    store.write_bars(daily(_random_walk(len(sessions)), sessions=sessions), ingested_at=NOW)
    friday_evening = XNYS.session_close(date(2026, 11, 27)) + timedelta(hours=2)
    healthy = run_bar_checks(
        store,
        friday_evening,
        instrument_id="ETF:SPY",
        source="alpaca",
        interval=BarInterval.D1,
        calendar=XNYS,
        lookback=timedelta(days=60),
        latency=LATENCY,
    )
    assert healthy.tradable, healthy.counts()
    tuesday_evening = datetime(2026, 12, 1, 23, 0, tzinfo=UTC)  # Monday's and Tuesday's bars never arrived
    stale = run_bar_checks(
        store,
        tuesday_evening,
        instrument_id="ETF:SPY",
        source="alpaca",
        interval=BarInterval.D1,
        calendar=XNYS,
        lookback=timedelta(days=60),
        latency=LATENCY,
    )
    assert not stale.tradable
    assert stale.counts()["stale"] == 1
    assert QualityFlag.GAP_BEFORE in set(stale.flags_by_time().values())
