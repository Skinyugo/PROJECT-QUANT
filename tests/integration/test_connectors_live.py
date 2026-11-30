"""Smoke tests against the real APIs. Opt in with ``MATS_LIVE_TESTS=1``; keyed sources also need keys.

They check that each parser still understands the live response format, not that values are "right".
"""

from __future__ import annotations

import os
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import pytest

from mats.data.availability import ReleaseRule
from mats.data.connectors import alpaca, cboe, cftc, defillama, eia, fred, oanda
from mats.data.connectors.ccxt_source import CcxtConnector, make_exchange
from mats.data.connectors.http import HttpClient
from mats.data.store import MemoryStore
from mats.data.store.archive import RawArchive

pytestmark = pytest.mark.live
NOW = datetime.now(UTC)


def needs(*names: str) -> None:
    missing = [n for n in names if not os.environ.get(n)]
    if missing:
        pytest.skip(f"set {', '.join(missing)} to run this live test")


@pytest.fixture
def archive(tmp_path: Path) -> RawArchive:
    return RawArchive(tmp_path / "archive")


def test_cftc_cot_live(archive: RawArchive) -> None:
    connector = cftc.CftcCotConnector(HttpClient("cftc", cftc.BASE_URL, archive=archive))
    frame = connector.positions(["067651"], start=NOW.date() - timedelta(days=60))
    assert frame.height > 0
    MemoryStore().write_observations(frame, ingested_at=NOW)
    assert all(t.weekday() in (0, 4) for t in frame["available_at"].to_list())  # Friday, or Monday if delayed


def test_cboe_vix_live(archive: RawArchive) -> None:
    frame = cboe.CboeIndexConnector(HttpClient("cboe", cboe.BASE_URL, archive=archive)).history("VIX")
    assert frame.height > 5000
    assert frame["event_time"].max() > NOW - timedelta(days=10)  # type: ignore[operator]


def test_defillama_live(archive: RawArchive) -> None:
    connector = defillama.DefiLlamaConnector(HttpClient("defillama", defillama.BASE_URL, archive=archive))
    frame = connector.stablecoin_supply()
    assert frame["value"].max() > 1e10  # type: ignore[operator]


@pytest.mark.parametrize("exchange_id", ["coinbase", "kraken"])
def test_ccxt_public_ohlcv_live(exchange_id: str, archive: RawArchive) -> None:
    connector = CcxtConnector(make_exchange(exchange_id), archive=archive)
    frame = connector.ohlcv("BTC/USD", "CRYPTO:BTC_USD", "1h", NOW - timedelta(hours=12), NOW)
    assert frame.height >= 6
    MemoryStore().write_bars(frame, ingested_at=NOW)


def test_fred_live(archive: RawArchive) -> None:
    needs("FRED_API_KEY")
    client = HttpClient("fred", fred.BASE_URL, archive=archive)
    frame = fred.FredConnector(client, os.environ["FRED_API_KEY"]).vintages(
        "UNRATE", ReleaseRule(time(8, 30), timedelta(hours=2)), start=date(2024, 1, 1)
    )
    assert frame.height > 24
    MemoryStore().write_observations(frame, ingested_at=NOW, vintages=True)


def test_eia_live(archive: RawArchive) -> None:
    needs("EIA_API_KEY")
    connector = eia.EiaConnector(HttpClient("eia", eia.BASE_URL, archive=archive), os.environ["EIA_API_KEY"])
    assert connector.weekly_stocks("WCESTUS1", start=date(2025, 1, 1)).height > 40
    assert connector.futures_settlements("RCLC1", start=date(2025, 1, 1)).height > 150


def test_alpaca_live(archive: RawArchive) -> None:
    needs("ALPACA_API_KEY_ID", "ALPACA_API_SECRET_KEY")
    headers = alpaca.auth_headers(os.environ["ALPACA_API_KEY_ID"], os.environ["ALPACA_API_SECRET_KEY"])
    connector = alpaca.AlpacaConnector(
        HttpClient("alpaca", alpaca.DATA_URL, archive=archive, headers=headers)
    )
    bars = connector.stock_daily_bars(
        {"SPY": "ETF:SPY"}, NOW.date() - timedelta(days=30), NOW.date() - timedelta(days=1)
    )
    assert bars.height > 10
    actions = connector.corporate_actions({"SPY": "ETF:SPY"}, date(2024, 1, 1), NOW.date())
    assert actions.height > 0  # SPY pays quarterly dividends


def test_oanda_live(archive: RawArchive) -> None:
    needs("OANDA_API_TOKEN")
    headers = oanda.auth_headers(os.environ["OANDA_API_TOKEN"])
    connector = oanda.OandaConnector(
        HttpClient("oanda", oanda.PRACTICE_URL, archive=archive, headers=headers)
    )
    frame = connector.hourly_candles("EUR_USD", "FX:EUR_USD", NOW - timedelta(days=7), NOW)
    assert frame.height > 24
