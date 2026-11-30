from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from mats.core.enums import AssetClass
from mats.core.errors import ConfigError
from mats.data.calendars import get_calendar
from mats.data.reference import InstrumentMaster, Universe
from mats.data.store import MemoryStore

REPO = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def master() -> InstrumentMaster:
    return InstrumentMaster.from_directory(REPO / "configs" / "instruments")


def test_shipped_configuration_loads(master: InstrumentMaster) -> None:
    assert len(master.by_asset_class(AssetClass.ETF)) == 22
    assert len(master.by_asset_class(AssetClass.FX)) == 11
    cl = master.get("FUT:CL")
    assert cl.multiplier == 1000
    assert master.get("FX:USD_JPY").currency == "JPY"
    assert master.get("CRYPTO:BTC_USDT").vendor_symbol("binance") == "BTC/USDT"


def test_shipped_universe_loads(master: InstrumentMaster) -> None:
    universe = Universe.from_yaml(REPO / "configs" / "universes" / "core_v1.yaml", master)
    assert "ETF:SPY" in universe.members
    assert "FUT:CL" not in universe.members  # weekly-published data is not tradable daily
    assert universe.seasoning_sessions == 60


def _write(tmp_path: Path, body: str) -> Path:
    (tmp_path / "x.yaml").write_text(body)
    return tmp_path


BASE = """instruments:
  - id: {id}
    asset_class: {asset_class}
    symbol: SPY
    name: test
    currency: USD
    calendar: {calendar}
    tick_size: '0.01'
    lot_size: '1'
    primary_source: {primary}
    source_symbols:
      alpaca: SPY
"""


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"id": "ETF:SPY", "asset_class": "ETF", "calendar": "LSE", "primary": "alpaca"}, "unknown calendar"),
        ({"id": "FX:SPY", "asset_class": "ETF", "calendar": "XNYS", "primary": "alpaca"}, "prefix must be"),
        (
            {"id": "ETF:SPY", "asset_class": "ETF", "calendar": "XNYS", "primary": "oanda"},
            "no entry in source_symbols",
        ),
        (
            {"id": "spy", "asset_class": "ETF", "calendar": "XNYS", "primary": "alpaca"},
            "invalid instrument id",
        ),
    ],
)
def test_invalid_instruments_fail_at_load(tmp_path: Path, fields: dict[str, str], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        InstrumentMaster.from_directory(_write(tmp_path, BASE.format(**fields)))


def test_duplicate_ids_rejected(tmp_path: Path) -> None:
    one = BASE.format(id="ETF:SPY", asset_class="ETF", calendar="XNYS", primary="alpaca")
    body = one + one.split("instruments:\n", 1)[1]
    with pytest.raises(ConfigError, match="duplicate instrument id"):
        InstrumentMaster.from_directory(_write(tmp_path, body))


def _daily_bars(instrument: str, sessions: list[date]) -> pl.DataFrame:
    cal = get_calendar("XNYS")
    ends = [cal.session_close(d) for d in sessions]
    return pl.DataFrame(
        {
            "instrument_id": [instrument] * len(ends),
            "interval": ["1d"] * len(ends),
            "source": ["alpaca"] * len(ends),
            "event_time": ends,
            "available_at": [e + timedelta(minutes=20) for e in ends],
            "open": [1.0] * len(ends),
            "high": [1.0] * len(ends),
            "low": [1.0] * len(ends),
            "close": [1.0] * len(ends),
        }
    )


def test_membership_needs_seasoned_history_available_at_the_time(master: InstrumentMaster) -> None:
    cal = get_calendar("XNYS")
    sessions = cal.sessions(date(2026, 1, 2), date(2026, 6, 30))
    store = MemoryStore()
    store.write_bars(_daily_bars("ETF:SPY", sessions), ingested_at=datetime(2026, 11, 30, tzinfo=UTC))
    store.write_bars(_daily_bars("ETF:GLD", sessions[40:]), ingested_at=datetime(2026, 11, 30, tzinfo=UTC))
    universe = Universe("test", ("ETF:SPY", "ETF:GLD"), seasoning_sessions=60)
    at_60th = cal.session_close(sessions[59]) + timedelta(minutes=20)
    assert universe.members_as_of(at_60th, store, master) == ["ETF:SPY"]
    assert universe.members_as_of(at_60th - timedelta(seconds=1), store, master) == []
    at_100th = cal.session_close(sessions[99]) + timedelta(minutes=20)
    assert universe.members_as_of(at_100th, store, master) == ["ETF:GLD", "ETF:SPY"]
