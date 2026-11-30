from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest

from mats.core.errors import DataError
from mats.data.calendars import get_calendar
from mats.data.reference.corporate_actions import adjusted_bars, adjustment_factors
from mats.data.store import MemoryStore

CAL = get_calendar("XNYS")
SESSIONS = CAL.sessions(date(2026, 3, 2), date(2026, 3, 13))  # 10 sessions
INGESTED = datetime(2026, 11, 30, tzinfo=UTC)


def _store(closes: list[float], actions: list[dict[str, object]]) -> MemoryStore:
    ends = [CAL.session_close(d) for d in SESSIONS[: len(closes)]]
    store = MemoryStore()
    store.write_bars(
        pl.DataFrame(
            {
                "instrument_id": ["ETF:XYZ"] * len(ends),
                "interval": ["1d"] * len(ends),
                "source": ["alpaca"] * len(ends),
                "event_time": ends,
                "available_at": [e + timedelta(minutes=20) for e in ends],
                "open": closes,
                "high": closes,
                "low": closes,
                "close": closes,
                "volume": [1000.0] * len(ends),
            }
        ),
        ingested_at=INGESTED,
    )
    if actions:
        store.write_corporate_actions(pl.DataFrame(actions), ingested_at=INGESTED)
    return store


def _after(session_index: int) -> datetime:
    return CAL.session_close(SESSIONS[session_index]) + timedelta(minutes=30)


SPLIT = {
    "instrument_id": "ETF:XYZ",
    "action_type": "split",
    "ex_date": SESSIONS[3],
    "source": "alpaca",
    "available_at": datetime(2026, 2, 1, tzinfo=UTC),
    "split_ratio": 4.0,
}


def test_split_adjusts_history_only_once_effective() -> None:
    store = _store([400.0, 404.0, 408.0, 103.0, 104.0], [SPLIT])
    before = adjusted_bars(store, _after(2), instrument_id="ETF:XYZ", source="alpaca")
    assert before["adj_close"].to_list() == [400.0, 404.0, 408.0]  # announced, but ex-date not reached
    after = adjusted_bars(store, _after(4), instrument_id="ETF:XYZ", source="alpaca")
    assert after["adj_close"].to_list() == [100.0, 101.0, 102.0, 103.0, 104.0]
    assert after["close"].to_list() == [400.0, 404.0, 408.0, 103.0, 104.0]  # raw prices kept for levels
    assert after["adj_volume"].to_list()[:3] == [4000.0, 4000.0, 4000.0]


def test_dividend_uses_prior_close_total_return_factor() -> None:
    dividend = {
        **SPLIT,
        "action_type": "cash_dividend",
        "split_ratio": None,
        "cash_amount": 2.0,
        "currency": "USD",
    }
    store = _store([100.0, 100.0, 100.0, 99.0], [dividend])
    out = adjusted_bars(store, _after(3), instrument_id="ETF:XYZ", source="alpaca")
    assert out["adj_close"].to_list()[:3] == pytest.approx([98.0, 98.0, 98.0])
    returns = out["adj_close"].pct_change().to_list()
    assert returns[3] == pytest.approx(99.0 / 98.0 - 1.0)  # total return on the ex-date


def test_returns_are_invariant_to_later_actions_but_levels_are_not() -> None:
    store = _store([400.0, 404.0, 408.0, 103.0, 104.0, 105.0], [SPLIT])
    early = adjusted_bars(store, _after(2), instrument_id="ETF:XYZ", source="alpaca")
    late = adjusted_bars(store, _after(5), instrument_id="ETF:XYZ", source="alpaca").head(early.height)
    assert early["adj_close"].pct_change().to_list()[1:] == pytest.approx(
        late["adj_close"].pct_change().to_list()[1:]
    )
    # Levels differ: using `late` levels at the earlier date would leak the future split.
    assert early["adj_close"].to_list() != late["adj_close"].to_list()


def test_invalid_actions_fail_loudly() -> None:
    bars = pl.DataFrame({"event_time": [CAL.session_close(SESSIONS[0])], "close": [10.0]})
    bad_split = pl.DataFrame([{**SPLIT, "ex_date": SESSIONS[1], "split_ratio": 0.0}])
    with pytest.raises(DataError, match="invalid ratio"):
        adjustment_factors(bars, bad_split, _after(5))
    huge = pl.DataFrame(
        [
            {
                **SPLIT,
                "action_type": "cash_dividend",
                "ex_date": SESSIONS[1],
                "split_ratio": None,
                "cash_amount": 10.0,
            }
        ]
    )
    with pytest.raises(DataError, match=">= prior close"):
        adjustment_factors(bars, huge, _after(5))
