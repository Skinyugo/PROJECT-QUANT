"""FRED/ALFRED, EIA, CFTC, Cboe, and DefiLlama parsing and availability."""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from typing import Any, ClassVar
from urllib.parse import parse_qs

import httpx
import pytest

from mats.core.errors import ConnectorError
from mats.data.availability import ReleaseRule
from mats.data.connectors import cboe, cftc, defillama, eia, fred
from mats.data.flags import QualityFlag
from mats.data.store import MemoryStore

from .conftest import NOW, json_response


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)  # type: ignore[misc]


class TestFred:
    PAGES: ClassVar[list[dict[str, Any]]] = [
        {
            "count": 3,
            "offset": 0,
            "limit": 2,
            "observations": [
                {
                    "realtime_start": "2026-02-06",
                    "realtime_end": "2026-03-05",
                    "date": "2026-01-01",
                    "value": "150",
                },
                {
                    "realtime_start": "2026-03-06",
                    "realtime_end": "9999-12-31",
                    "date": "2026-01-01",
                    "value": "135",
                },
            ],
        },
        {
            "count": 3,
            "offset": 2,
            "limit": 2,
            "observations": [
                {
                    "realtime_start": "2026-03-06",
                    "realtime_end": "9999-12-31",
                    "date": "2026-02-01",
                    "value": ".",
                },
            ],
        },
    ]

    def test_vintages_parse_page_and_feed_the_store(self, make_client) -> None:  # type: ignore[no-untyped-def]
        pages = iter(self.PAGES)
        client, requests, _ = make_client("fred", fred.BASE_URL, lambda r: json_response(next(pages)))
        rule = ReleaseRule(release_time=time(8, 30), lag=timedelta(hours=2))
        frame = fred.FredConnector(client, api_key="k").vintages("PAYEMS", rule)
        assert frame.height == 3
        assert frame["value"].to_list() == [150.0, 135.0, None]
        assert frame["available_at"].to_list()[0] == utc(2026, 2, 6, 15, 30)  # 08:30 ET + 2h, EST
        query = parse_qs(requests[0].url.query.decode())
        assert query["realtime_start"] == ["1776-07-04"]
        assert parse_qs(requests[1].url.query.decode())["offset"] == ["2"]

        store = MemoryStore()
        store.write_observations(frame, ingested_at=NOW, vintages=True)
        before = store.observations_as_of(utc(2026, 3, 1), series_ids=["FRED:PAYEMS"])
        assert before["value"].to_list() == [150.0]
        after = store.observations_as_of(utc(2026, 3, 7), series_ids=["FRED:PAYEMS"])
        assert after["value"].to_list() == [135.0, None]

    def test_unexpected_payload(self, make_client) -> None:  # type: ignore[no-untyped-def]
        client, _, _ = make_client("fred", fred.BASE_URL, lambda r: json_response({"error_message": "bad"}))
        with pytest.raises(ConnectorError, match="unexpected response"):
            fred.FredConnector(client, api_key="k").vintages("PAYEMS", ReleaseRule())


class TestEia:
    def test_weekly_stocks_use_the_wpsr_release(self, make_client) -> None:  # type: ignore[no-untyped-def]
        payload = {
            "response": {
                "total": 2,
                "frequency": "weekly",
                "data": [
                    {"period": "2026-11-13", "series": "WCESTUS1", "value": "430,123", "units": "MBBL"},
                    {"period": "2026-11-20", "series": "WCESTUS1", "value": 428000, "units": "MBBL"},
                ],
            }
        }
        client, requests, _ = make_client("eia", eia.BASE_URL, lambda r: json_response(payload))
        frame = eia.EiaConnector(client, api_key="k").weekly_stocks("WCESTUS1")
        assert frame["value"].to_list() == [430123.0, 428000.0]
        assert frame["available_at"].to_list() == [utc(2026, 11, 18, 15, 30), utc(2026, 11, 25, 15, 30)]
        assert frame["series_id"].to_list() == ["EIA:WCESTUS1"] * 2
        assert all(f & QualityFlag.REVISION_RISK for f in frame["quality_flags"].to_list())
        assert requests[0].url.path.endswith("/petroleum/stoc/wstk/data/")
        assert parse_qs(requests[0].url.query.decode())["facets[series][]"] == ["WCESTUS1"]

    def test_futures_settlements_are_stamped_at_1430_et(self, make_client) -> None:  # type: ignore[no-untyped-def]
        payload = {
            "response": {"total": 1, "data": [{"period": "2026-11-16", "series": "RCLC1", "value": 58.1}]}
        }
        client, _, _ = make_client("eia", eia.BASE_URL, lambda r: json_response(payload))
        frame = eia.EiaConnector(client, api_key="k").futures_settlements("RCLC1")
        assert frame["event_time"].to_list() == [utc(2026, 11, 16, 19, 30)]
        assert frame["available_at"].to_list() == [utc(2026, 11, 25, 22, 0)]  # weekly publication


class TestCftc:
    RECORD: ClassVar[dict[str, str]] = {
        "market_and_exchange_names": "CRUDE OIL, LIGHT SWEET - NEW YORK MERCANTILE EXCHANGE",
        "report_date_as_yyyy_mm_dd": "2026-11-17T00:00:00.000",
        "cftc_contract_market_code": "067651",
        "open_interest_all": "1800000",
        "noncomm_positions_long_all": "300000",
        "noncomm_positions_short_all": "120000",
        "comm_positions_long_all": "700000",
        "comm_positions_short_all": "900000",
    }

    def test_positions_become_available_on_friday(self, make_client) -> None:  # type: ignore[no-untyped-def]
        client, requests, _ = make_client("cftc", cftc.BASE_URL, lambda r: json_response([self.RECORD]))
        frame = cftc.CftcCotConnector(client).positions(["067651"], start=date(2026, 1, 1))
        values = dict(zip(frame["series_id"].to_list(), frame["value"].to_list(), strict=True))
        assert values["COT:067651:NONCOMM_NET"] == 180000.0
        assert values["COT:067651:COMM_NET"] == -200000.0
        assert set(frame["available_at"].to_list()) == {utc(2026, 11, 20, 20, 30)}
        assert set(frame["event_time"].to_list()) == {utc(2026, 11, 17)}
        where = parse_qs(requests[0].url.query.decode())["$where"][0]
        assert "cftc_contract_market_code in('067651')" in where

    def test_rejects_malformed_codes(self, make_client) -> None:  # type: ignore[no-untyped-def]
        client, _, _ = make_client("cftc", cftc.BASE_URL, lambda r: json_response([]))
        with pytest.raises(ValueError, match="invalid CFTC contract market code"):
            cftc.CftcCotConnector(client).positions(["067651') OR 1=1 --"])


class TestCboe:
    def test_vix_history(self, make_client) -> None:  # type: ignore[no-untyped-def]
        # Rows observed live: Cboe publishes holiday values (extended-hours sessions) such as Thanksgiving.
        body = (
            b"DATE,OPEN,HIGH,LOW,CLOSE\n"
            b"11/25/2026,28.16,34.95,27.49,28.29\n"
            b"11/26/2026,27.18,27.54,26.57,26.80\n"
            b"11/27/2026,24.89,27.52,23.81,23.81\n"
        )
        client, _, _ = make_client("cboe", cboe.BASE_URL, lambda r: httpx.Response(200, content=body))
        frame = cboe.CboeIndexConnector(client).history("VIX")
        assert frame["value"].to_list() == [28.29, 26.80, 23.81]
        assert frame["event_time"].to_list() == [
            utc(2026, 11, 25, 21, 15),  # 16:15 ET
            utc(2026, 11, 26, 21, 15),  # holiday row, stamped 16:15 ET
            utc(2026, 11, 27, 18, 15),  # half day: 13:00 close + 15 min
        ]
        assert frame["available_at"].to_list()[0] == utc(2026, 11, 26, 14, 0)  # next day 09:00 ET
        off_session = [bool(f & QualityFlag.OFF_SESSION) for f in frame["quality_flags"].to_list()]
        assert off_session == [False, True, False]
        assert all(f & QualityFlag.REVISION_RISK for f in frame["quality_flags"].to_list())

    def test_missing_columns_and_unknown_index(self, make_client) -> None:  # type: ignore[no-untyped-def]
        client, _, _ = make_client(
            "cboe", cboe.BASE_URL, lambda r: httpx.Response(200, content=b"Date,Value\n")
        )
        with pytest.raises(ConnectorError, match="need DATE and CLOSE"):
            cboe.CboeIndexConnector(client).history("VIX")
        with pytest.raises(ValueError, match="unsupported Cboe index"):
            cboe.CboeIndexConnector(client).history("SKEW")


def test_defillama_stablecoin_supply(make_client) -> None:  # type: ignore[no-untyped-def]
    points = [
        {"date": "1764460800", "totalCirculatingUSD": {"peggedUSD": 300e9, "peggedEUR": 1e9}},
        {"date": "1764547200", "totalCirculatingUSD": {"peggedUSD": 301e9}},
    ]
    client, _, _ = make_client("defillama", defillama.BASE_URL, lambda r: json_response(points))
    frame = defillama.DefiLlamaConnector(client).stablecoin_supply()
    assert frame["value"].to_list() == [301e9, 301e9]
    assert frame["available_at"].to_list()[0] == frame["event_time"].to_list()[0] + timedelta(days=1)
