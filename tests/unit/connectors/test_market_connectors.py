"""Alpaca, OANDA, and CCXT parsing: bar-end timestamps, completeness, and availability."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import Any
from urllib.parse import parse_qs

import pytest

from mats.core.clock import FixedClock
from mats.core.errors import DataError
from mats.data.connectors import alpaca, oanda
from mats.data.connectors.ccxt_source import CcxtConnector
from mats.data.store import MemoryStore

from .conftest import NOW, json_response


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)  # type: ignore[misc]


def _bar(t: str, close: float) -> dict[str, Any]:
    return {"t": t, "o": close, "h": close + 1, "l": close - 1, "c": close, "v": 1000, "n": 10, "vw": close}


class TestAlpaca:
    def test_daily_bars_end_at_the_session_close(self, make_client) -> None:  # type: ignore[no-untyped-def]
        pages = iter(
            [
                {"bars": {"SPY": [_bar("2026-01-05T05:00:00Z", 690.0)]}, "next_page_token": "p2"},
                {"bars": {"SPY": [_bar("2026-11-27T05:00:00Z", 700.0)]}, "next_page_token": None},
            ]
        )
        client, requests, _ = make_client("alpaca", alpaca.DATA_URL, lambda r: json_response(next(pages)))
        frame = alpaca.AlpacaConnector(client).stock_daily_bars(
            {"SPY": "ETF:SPY"}, date(2026, 1, 1), date(2026, 11, 27)
        )
        assert frame["event_time"].to_list() == [utc(2026, 1, 5, 21, 0), utc(2026, 11, 27, 18, 0)]  # half day
        assert frame["available_at"].to_list()[0] == utc(2026, 1, 5, 21, 20)
        assert parse_qs(requests[0].url.query.decode())["adjustment"] == ["raw"]
        assert parse_qs(requests[1].url.query.decode())["page_token"] == ["p2"]
        store = MemoryStore()
        store.write_bars(frame, ingested_at=NOW)
        morning = store.bars_as_of(utc(2026, 1, 5, 15, 0), instrument_ids=["ETF:SPY"], interval="1d")
        assert morning.is_empty()  # the day's bar is not known during the session

    def test_bar_on_a_holiday_is_rejected(self, make_client) -> None:  # type: ignore[no-untyped-def]
        payload = {"bars": {"SPY": [_bar("2026-11-26T05:00:00Z", 700.0)]}, "next_page_token": None}
        client, _, _ = make_client("alpaca", alpaca.DATA_URL, lambda r: json_response(payload))
        with pytest.raises(DataError, match="non-session"):
            alpaca.AlpacaConnector(client).stock_daily_bars(
                {"SPY": "ETF:SPY"}, date(2026, 11, 26), date(2026, 11, 26)
            )

    def test_crypto_drops_incomplete_bars(self, make_client) -> None:  # type: ignore[no-untyped-def]
        bars = [
            _bar("2026-11-30T10:00:00Z", 1.0),
            _bar("2026-11-30T11:00:00Z", 2.0),
            _bar("2026-11-30T12:00:00Z", 3.0),
        ]
        payload = {"bars": {"BTC/USD": bars}, "next_page_token": None}
        client, _, _ = make_client("alpaca", alpaca.DATA_URL, lambda r: json_response(payload))
        frame = alpaca.AlpacaConnector(client).crypto_hourly_bars(
            {"BTC/USD": "CRYPTO:BTC_USD"}, utc(2026, 11, 30, 10), utc(2026, 11, 30, 13), now=NOW
        )
        assert frame["event_time"].to_list() == [utc(2026, 11, 30, 11), utc(2026, 11, 30, 12)]

    def test_corporate_actions(self, make_client) -> None:  # type: ignore[no-untyped-def]
        payload = {
            "corporate_actions": {
                "forward_splits": [{"symbol": "XLK", "new_rate": 2, "old_rate": 1, "ex_date": "2025-12-05"}],
                "reverse_splits": [{"symbol": "USO", "new_rate": 1, "old_rate": 8, "ex_date": "2020-04-29"}],
                "cash_dividends": [{"symbol": "SPY", "rate": 1.8, "ex_date": "2026-09-19"}],
            },
            "next_page_token": None,
        }
        client, _, _ = make_client("alpaca", alpaca.DATA_URL, lambda r: json_response(payload))
        symbols = {"XLK": "ETF:XLK", "USO": "ETF:USO", "SPY": "ETF:SPY"}
        frame = alpaca.AlpacaConnector(client).corporate_actions(
            symbols, date(2020, 1, 1), date(2026, 11, 30)
        )
        by_id = {r["instrument_id"]: r for r in frame.iter_rows(named=True)}
        assert by_id["ETF:XLK"]["split_ratio"] == 2.0
        assert by_id["ETF:USO"]["split_ratio"] == pytest.approx(0.125)
        assert by_id["ETF:SPY"]["cash_amount"] == 1.8
        assert by_id["ETF:SPY"]["available_at"] == utc(2026, 9, 19, 4, 0)  # ex-date 00:00 EDT
        MemoryStore().write_corporate_actions(frame, ingested_at=NOW)  # store accepts the frame


class TestOanda:
    def test_complete_hourly_candles_with_spreads(self, make_client) -> None:  # type: ignore[no-untyped-def]
        candles = [
            {
                "complete": True,
                "volume": 120,
                "time": "2026-11-30T09:00:00.000000000Z",
                "mid": {"o": "1.05000", "h": "1.05100", "l": "1.04900", "c": "1.05050"},
                "bid": {"o": "1.04995", "h": "1.05095", "l": "1.04895", "c": "1.05045"},
                "ask": {"o": "1.05005", "h": "1.05105", "l": "1.04905", "c": "1.05055"},
            },
            {
                "complete": False,
                "volume": 40,
                "time": "2026-11-30T10:00:00.000000000Z",
                "mid": {"o": "1", "h": "1", "l": "1", "c": "1"},
                "bid": {"c": "1"},
                "ask": {"c": "1"},
            },
        ]
        client, requests, _ = make_client(
            "oanda", oanda.PRACTICE_URL, lambda r: json_response({"candles": candles})
        )
        frame = oanda.OandaConnector(client).hourly_candles(
            "EUR_USD", "FX:EUR_USD", utc(2026, 11, 30, 9), utc(2026, 11, 30, 11)
        )
        assert frame.height == 1
        row = frame.row(0, named=True)
        assert row["event_time"] == utc(2026, 11, 30, 10)
        assert row["ask_close"] - row["bid_close"] == pytest.approx(0.0001)
        assert parse_qs(requests[0].url.query.decode())["price"] == ["MBA"]

    def test_long_ranges_are_windowed(self, make_client) -> None:  # type: ignore[no-untyped-def]
        client, requests, _ = make_client(
            "oanda", oanda.PRACTICE_URL, lambda r: json_response({"candles": []})
        )
        oanda.OandaConnector(client).hourly_candles(
            "EUR_USD", "FX:EUR_USD", utc(2026, 1, 1), utc(2026, 11, 30)
        )
        assert len(requests) == 2  # 5000-hour windows


class FakeExchange:
    id = "coinbase"

    def __init__(self, candles: list[list[Any]], funding: list[dict[str, Any]] | None = None) -> None:
        self.candles = candles
        self.funding = funding or []
        self.calls: list[int | None] = []

    def fetch_ohlcv(
        self, symbol: str, timeframe: str, since: int | None, limit: int | None
    ) -> list[list[Any]]:
        self.calls.append(since)
        return [c for c in self.candles if since is None or c[0] >= since][: limit or 1000]

    def fetch_funding_rate_history(
        self, symbol: str, since: int | None, limit: int | None
    ) -> list[dict[str, Any]]:
        return [f for f in self.funding if since is None or f["timestamp"] >= since][: limit or 1000]


def _ms(ts: datetime) -> int:
    return int(ts.timestamp() * 1000)


def test_ccxt_ohlcv_paginates_and_drops_the_open_candle() -> None:
    start = utc(2026, 11, 30, 0)
    candles = [[_ms(start + timedelta(hours=h)), 1.0, 2.0, 0.5, 1.5, 10.0] for h in range(13)]
    exchange = FakeExchange(candles)
    connector = CcxtConnector(exchange, clock=FixedClock(NOW), page=5)
    frame = connector.ohlcv("BTC/USD", "CRYPTO:BTC_USD", "1h", start, utc(2026, 12, 1))
    assert frame.height == 12  # the 12:00 candle is still open at NOW
    assert frame["event_time"].to_list()[0] == utc(2026, 11, 30, 1)
    assert frame["source"].unique().to_list() == ["coinbase"]
    assert len(exchange.calls) >= 3


def test_ccxt_funding_rates() -> None:
    start = utc(2026, 11, 29)
    funding = [
        {"timestamp": _ms(start + timedelta(hours=8 * i)), "fundingRate": 0.0001 * i} for i in range(4)
    ]
    connector = CcxtConnector(FakeExchange([], funding), clock=FixedClock(NOW), page=2)
    frame = connector.funding_rates("BTC/USDT:USDT", start)
    assert frame.height == 4
    assert frame["series_id"].unique().to_list() == ["FUNDING:COINBASE:BTC/USDT:USDT"]
    assert frame["value"].to_list() == pytest.approx([0.0, 0.0001, 0.0002, 0.0003])
