from __future__ import annotations

import json
from datetime import date, time, timedelta
from pathlib import Path

from typer.testing import CliRunner

from mats.cli import app
from mats.core.audit import AuditLog, verify_log
from mats.core.clock import FixedClock
from mats.data.availability import ReleaseRule
from mats.data.connectors import cftc, fred
from mats.data.ingest import IngestContext, ingest_cot, ingest_fred, load_fred_rules, load_ids
from mats.data.store import MemoryStore

from .conftest import NOW, json_response

REPO = Path(__file__).resolve().parents[3]


def test_source_configs_load() -> None:
    rules = load_fred_rules(REPO / "configs" / "sources" / "fred.yaml")
    assert rules["PAYEMS"] == ReleaseRule(time(8, 30), timedelta(minutes=120))
    assert rules["DGS10"].release_time is None
    assert "067651" in load_ids(REPO / "configs" / "sources" / "cftc.yaml", "markets")
    assert "RCLC1" in load_ids(REPO / "configs" / "sources" / "eia.yaml", "futures_settlements")


def test_ingest_jobs_write_and_audit(make_client, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    fred_payload = {
        "count": 1,
        "observations": [
            {
                "realtime_start": "2026-11-07",
                "realtime_end": "9999-12-31",
                "date": "2026-10-01",
                "value": "4.4",
            }
        ],
    }
    cot_record = {
        "report_date_as_yyyy_mm_dd": "2026-11-17T00:00:00.000",
        "cftc_contract_market_code": "099741",
        "open_interest_all": "700000",
        "noncomm_positions_long_all": "200000",
        "noncomm_positions_short_all": "150000",
        "comm_positions_long_all": "300000",
        "comm_positions_short_all": "350000",
    }
    fred_client, _, _ = make_client("fred", fred.BASE_URL, lambda r: json_response(fred_payload))
    cot_client, _, _ = make_client("cftc", cftc.BASE_URL, lambda r: json_response([cot_record]))
    store = MemoryStore()
    audit_path = tmp_path / "audit.jsonl"
    with AuditLog(audit_path, FixedClock(NOW)) as audit:
        ctx = IngestContext(store, FixedClock(NOW), audit)
        ingest_fred(ctx, fred.FredConnector(fred_client, "k"), {"UNRATE": ReleaseRule(time(8, 30))})
        ingest_cot(ctx, cftc.CftcCotConnector(cot_client), ["099741"], date(2026, 1, 1))
    assert store.observations_as_of(NOW, series_ids=["FRED:UNRATE"])["value"].to_list() == [4.4]
    assert store.observations_as_of(NOW, series_ids=["COT:099741:NONCOMM_NET"])["value"].to_list() == [
        50000.0
    ]
    assert verify_log(audit_path) == 2
    first = json.loads(audit_path.read_text().splitlines()[0])
    assert first["payload"]["job"] == "fred"
    assert first["payload"]["new"] == 1


def test_cli_help_and_snapshot(tmp_path: Path) -> None:
    runner = CliRunner()
    assert runner.invoke(app, ["--help"]).exit_code == 0
    assert "macro" in runner.invoke(app, ["data", "ingest", "--help"]).output
    result = runner.invoke(
        app,
        [
            "data",
            "snapshot",
            "--out",
            str(tmp_path / "ds"),
            "--label",
            "empty",
            "--store",
            f"parquet:{tmp_path}/s",
        ],
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "ds" / "manifest.json").exists()
    bad = runner.invoke(
        app, ["data", "snapshot", "--out", str(tmp_path / "x"), "--label", "y", "--store", "sqlite:z"]
    )
    assert bad.exit_code != 0


def test_market_ingest_jobs_route_instruments_by_primary_source(make_client) -> None:  # type: ignore[no-untyped-def]
    from datetime import UTC, datetime

    from mats.data.connectors import alpaca, cboe, defillama, eia, oanda
    from mats.data.connectors.ccxt_source import CcxtConnector
    from mats.data.ingest import (
        ingest_alpaca_equities,
        ingest_cboe,
        ingest_ccxt_hourly,
        ingest_defillama,
        ingest_eia,
        ingest_oanda_hourly,
    )
    from mats.data.reference import InstrumentMaster

    from .test_market_connectors import FakeExchange

    master = InstrumentMaster.from_directory(REPO / "configs" / "instruments")
    store = MemoryStore()
    ctx = IngestContext(store, FixedClock(NOW))
    requested: list[str] = []

    def alpaca_handler(request):  # type: ignore[no-untyped-def]
        if request.url.path == "/v2/stocks/bars":
            requested.extend(request.url.params["symbols"].split(","))
            return json_response(
                {"bars": {"SPY": [{"t": "2026-11-27T05:00:00Z", "o": 1, "h": 2, "l": 0.5, "c": 1.5}]}}
            )
        return json_response({"corporate_actions": {}, "next_page_token": None})

    alpaca_client, _, _ = make_client("alpaca", alpaca.DATA_URL, alpaca_handler)
    results = ingest_alpaca_equities(
        ctx, alpaca.AlpacaConnector(alpaca_client), master, date(2026, 11, 27), date(2026, 11, 27)
    )
    assert len(requested) == 22  # every ETF, nothing else
    assert results[0].new == 1

    candle = {
        "complete": True,
        "volume": 1,
        "time": "2026-11-30T09:00:00Z",
        "mid": {"o": "1", "h": "1", "l": "1", "c": "1"},
        "bid": {"c": "1"},
        "ask": {"c": "1"},
    }
    oanda_client, oanda_requests, _ = make_client(
        "oanda", oanda.PRACTICE_URL, lambda r: json_response({"candles": [candle]})
    )
    window = (datetime(2026, 11, 30, 9, tzinfo=UTC), datetime(2026, 11, 30, 11, tzinfo=UTC))
    ingest_oanda_hourly(ctx, oanda.OandaConnector(oanda_client), master, *window)
    assert len(oanda_requests) == 11  # one per FX instrument

    start = datetime(2026, 11, 30, 0, tzinfo=UTC)
    exchange = FakeExchange([[int(start.timestamp() * 1000), 1.0, 1.0, 1.0, 1.0, 1.0]])
    ccxt_results = ingest_ccxt_hourly(ctx, CcxtConnector(exchange, clock=FixedClock(NOW)), master, start, NOW)
    assert len(ccxt_results) == 2  # BTC_USD and ETH_USD use coinbase; the USDT pairs use binance

    eia_payload = {"response": {"total": 1, "data": [{"period": "2026-11-20", "value": 1.0}]}}
    eia_client, _, _ = make_client("eia", eia.BASE_URL, lambda r: json_response(eia_payload))
    ingest_eia(
        ctx, eia.EiaConnector(eia_client, "k"), weekly_stocks=["WCESTUS1"], futures=["RCLC1"], spot=["RWTC"]
    )
    cboe_client, _, _ = make_client(
        "cboe", cboe.BASE_URL, lambda r: httpx_response(b"DATE,CLOSE\n11/27/2026,14.0\n")
    )
    ingest_cboe(ctx, cboe.CboeIndexConnector(cboe_client), ["VIX"])
    llama_client, _, _ = make_client(
        "defillama",
        defillama.BASE_URL,
        lambda r: json_response([{"date": "1764460800", "totalCirculatingUSD": {"peggedUSD": 1.0}}]),
    )
    ingest_defillama(ctx, defillama.DefiLlamaConnector(llama_client))
    series = ["EIA:WCESTUS1", "EIA:RCLC1", "EIA:RWTC", "CBOE:VIX", "DEFILLAMA:STABLECOIN_SUPPLY_USD"]
    assert store.observations_as_of(NOW + timedelta(days=30), series_ids=series).height == 5


def httpx_response(body: bytes):  # type: ignore[no-untyped-def]
    import httpx

    return httpx.Response(200, content=body)
