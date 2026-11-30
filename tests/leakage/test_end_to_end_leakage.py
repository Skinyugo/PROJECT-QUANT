"""End-to-end leakage tests: data flows from connector payloads through the store to as-of reads.

Each test names a specific look-ahead trap and shows the pipeline refuses to fall into it.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from typing import Any

import httpx
import polars as pl

from mats.core.clock import FixedClock
from mats.core.time import NEW_YORK
from mats.data.calendars import DecisionSchedule, get_calendar
from mats.data.connectors import alpaca, cftc, eia
from mats.data.connectors.http import HttpClient
from mats.data.futures import build_continuous, calendar_roll_schedule, cl_contracts, positional_to_contracts
from mats.data.store import MemoryStore

INGESTED = datetime(2026, 11, 30, 12, tzinfo=UTC)
CME = get_calendar("CME_ENERGY")


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)  # type: ignore[misc]


def client(source: str, base: str, payload: Any) -> HttpClient:
    body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    return HttpClient(
        source,
        base,
        clock=FixedClock(INGESTED),
        transport=httpx.MockTransport(lambda r: httpx.Response(200, content=body)),
        sleep=lambda _: None,
    )


def test_cot_tuesday_positions_are_invisible_until_friday_release() -> None:
    record = {
        "report_date_as_yyyy_mm_dd": "2026-11-17T00:00:00.000",
        "cftc_contract_market_code": "067651",
        "open_interest_all": "1",
        "noncomm_positions_long_all": "10",
        "noncomm_positions_short_all": "4",
        "comm_positions_long_all": "1",
        "comm_positions_short_all": "1",
    }
    store = MemoryStore()
    frame = cftc.CftcCotConnector(client("cftc", cftc.BASE_URL, [record])).positions(["067651"])
    store.write_observations(frame, ingested_at=INGESTED)
    series = ["COT:067651:NONCOMM_NET"]
    thursday_decision = DecisionSchedule().at(date(2026, 11, 19))
    friday_before_release = utc(2026, 11, 20, 20, 29)
    friday_decision = DecisionSchedule().at(date(2026, 11, 20))
    assert store.observations_as_of(thursday_decision, series_ids=series).is_empty()
    assert store.observations_as_of(friday_before_release, series_ids=series).is_empty()
    assert store.observations_as_of(friday_decision, series_ids=series)["value"].to_list() == [6.0]


def test_daily_bar_stamped_at_midnight_is_not_known_during_its_session() -> None:
    payload = {
        "bars": {"SPY": [{"t": "2026-11-24T05:00:00Z", "o": 1, "h": 2, "l": 0.5, "c": 1.5, "v": 9}]},
        "next_page_token": None,
    }
    frame = alpaca.AlpacaConnector(client("alpaca", alpaca.DATA_URL, payload)).stock_daily_bars(
        {"SPY": "ETF:SPY"}, date(2026, 11, 24), date(2026, 11, 24)
    )
    store = MemoryStore()
    store.write_bars(frame, ingested_at=INGESTED)
    ids = ["ETF:SPY"]
    for moment in (utc(2026, 11, 24, 5, 0), utc(2026, 11, 24, 15, 0), utc(2026, 11, 24, 21, 19)):
        assert store.bars_as_of(moment, instrument_ids=ids, interval="1d").is_empty(), moment
    assert store.bars_as_of(utc(2026, 11, 24, 21, 30), instrument_ids=ids, interval="1d").height == 1


def test_weekly_published_futures_prices_lag_the_continuous_series() -> None:
    days = CME.sessions(date(2026, 11, 9), date(2026, 11, 20))
    rows = [{"period": d.isoformat(), "value": 60.0 + i} for i, d in enumerate(days)]
    store = MemoryStore()
    for position in ("RCLC1", "RCLC2"):
        offset = 0.0 if position == "RCLC1" else 1.0
        data = [{**r, "series": position, "value": r["value"] + offset} for r in rows]
        payload = {"response": {"total": len(data), "data": data}}
        frame = eia.EiaConnector(client("eia", eia.BASE_URL, payload), "k").futures_settlements(position)
        store.write_observations(frame, ingested_at=INGESTED)

    def continuous_as_of(as_of: datetime) -> pl.DataFrame:
        obs = store.observations_as_of(as_of, series_ids=["EIA:RCLC1", "EIA:RCLC2"])
        wide = (
            obs.with_columns(pl.col("series_id").str.replace("EIA:RCLC", "c"))
            .pivot(on="series_id", index=["event_time", "available_at"], values="value")
            .sort("event_time")
        )
        contracts = cl_contracts((2026, 12), (2027, 2), CME.is_session)
        mapped = positional_to_contracts(wide, contracts, lambda t: t.astimezone(NEW_YORK).date())
        rolls = calendar_roll_schedule(contracts, 5, CME.is_session)
        return build_continuous(mapped, rolls, lambda t: t.astimezone(NEW_YORK).date())

    # Friday 20 November: EIA has not yet published that week's prices (Wednesday 25th), so the latest
    # point is the previous Friday's settlement, even though the market knew Friday's price at 14:30 ET.
    friday_evening = utc(2026, 11, 20, 23, 0)
    latest = continuous_as_of(friday_evening)["event_time"].max()
    assert latest == CME.session_close(date(2026, 11, 13))
    after_release = continuous_as_of(utc(2026, 11, 25, 22, 0))["event_time"].max()
    assert after_release == CME.session_close(date(2026, 11, 20))
