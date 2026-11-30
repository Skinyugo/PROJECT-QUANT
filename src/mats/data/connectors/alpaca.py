"""Alpaca market data: US stock/ETF daily bars, crypto hourly bars, and corporate actions.

Timestamps: Alpaca stamps a bar at its *start*. A daily stock bar stamped 04:00/05:00 UTC (midnight New
York) covers the session that closes at 16:00 ET (13:00 on half days), so ``event_time`` is taken from the
XNYS calendar's close for that session date. Treating the midnight stamp as the bar time would leak the
whole day's prices into anything computed "as of" that morning.

Availability: on Alpaca's free plan, consolidated (SIP) data is served once it is more than 15 minutes old,
so daily bars are available at the close plus :data:`DAILY_LATENCY` (20 minutes); the 16:30 ET decision
time leaves 10 minutes of margin. Crypto hourly bars use :data:`CRYPTO_LATENCY`.

Corporate actions from this endpoint carry no declaration date, so ``available_at`` is the ex-date's
00:00 ET: the action is certainly known by the time the ex-date's prices reflect it.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import date, datetime, time, timedelta

import polars as pl

from mats.core.errors import ConnectorError, DataError
from mats.core.time import NEW_YORK, at_local, parse_utc
from mats.data.calendars.markets import UsEquityCalendar
from mats.data.connectors.frames import bar_frame, to_float
from mats.data.connectors.http import HttpClient

DATA_URL = "https://data.alpaca.markets"
DAILY_LATENCY = timedelta(minutes=20)
CRYPTO_LATENCY = timedelta(minutes=2)
_PAGE = 10_000
_SPLIT_TYPES = ("forward_splits", "reverse_splits")


def auth_headers(key_id: str, secret: str) -> dict[str, str]:
    """Headers Alpaca expects; pass them to :class:`HttpClient` (they are never archived)."""
    return {"APCA-API-KEY-ID": key_id, "APCA-API-SECRET-KEY": secret}


class AlpacaConnector:
    """Fetch bars and corporate actions from Alpaca's market data API."""

    source = "alpaca"

    def __init__(self, client: HttpClient, feed: str = "sip") -> None:
        """Use ``client`` (base URL :data:`DATA_URL`, auth headers set) and a stock data feed."""
        self._client = client
        self._feed = feed
        self._calendar = UsEquityCalendar()

    def _paged(self, path: str, params: dict[str, str | int], key: str) -> list[dict[str, object]]:
        merged: dict[str, list[dict[str, object]]] = {}
        token: str | None = None
        while True:
            query = dict(params) | ({"page_token": token} if token else {})
            payload = json.loads(self._client.get(path, query).body)
            if key not in payload:
                raise ConnectorError(f"alpaca: response to {path} has no {key!r}")
            for symbol, items in (payload[key] or {}).items():
                merged.setdefault(symbol, []).extend(items)
            token = payload.get("next_page_token")
            if not token:
                break
        return [{"__symbol": symbol, **item} for symbol, items in merged.items() for item in items]

    def stock_daily_bars(self, symbols: Mapping[str, str], start: date, end: date) -> pl.DataFrame:
        """Return unadjusted daily bars.

        Args:
            symbols: Vendor symbol -> instrument id, e.g. ``{"SPY": "ETF:SPY"}``.
            start: First session date.
            end: Last session date (the caller keeps it at least 16 minutes in the past on the free plan).

        Raises:
            DataError: A bar falls on a date that is not an NYSE session.
        """
        params: dict[str, str | int] = {
            "symbols": ",".join(symbols),
            "timeframe": "1Day",
            "start": start.isoformat(),
            "end": end.isoformat(),
            "adjustment": "raw",
            "feed": self._feed,
            "limit": _PAGE,
        }
        rows = []
        for bar in self._paged("/v2/stocks/bars", params, "bars"):
            session = parse_utc(str(bar["t"])).astimezone(NEW_YORK).date()
            if not self._calendar.is_session(session):
                raise DataError(f"alpaca: bar for {bar['__symbol']} on non-session {session}")
            close = self._calendar.session_close(session)
            rows.append(
                {
                    "instrument_id": symbols[str(bar["__symbol"])],
                    "interval": "1d",
                    "source": self.source,
                    "event_time": close,
                    "available_at": close + DAILY_LATENCY,
                    "open": to_float(bar["o"]),
                    "high": to_float(bar["h"]),
                    "low": to_float(bar["l"]),
                    "close": to_float(bar["c"]),
                    "volume": to_float(bar.get("v")),
                    "vwap": to_float(bar.get("vw")),
                    "trade_count": bar.get("n"),
                }
            )
        return bar_frame(rows)

    def crypto_hourly_bars(
        self, symbols: Mapping[str, str], start: datetime, end: datetime, now: datetime
    ) -> pl.DataFrame:
        """Return completed hourly crypto bars; bars still in progress at ``now`` are dropped."""
        params: dict[str, str | int] = {
            "symbols": ",".join(symbols),
            "timeframe": "1Hour",
            "start": start.isoformat(),
            "end": end.isoformat(),
            "limit": _PAGE,
        }
        rows = []
        for bar in self._paged("/v1beta3/crypto/us/bars", params, "bars"):
            bar_end = parse_utc(str(bar["t"])) + timedelta(hours=1)
            if bar_end > now:
                continue
            rows.append(
                {
                    "instrument_id": symbols[str(bar["__symbol"])],
                    "interval": "1h",
                    "source": self.source,
                    "event_time": bar_end,
                    "available_at": bar_end + CRYPTO_LATENCY,
                    "open": to_float(bar["o"]),
                    "high": to_float(bar["h"]),
                    "low": to_float(bar["l"]),
                    "close": to_float(bar["c"]),
                    "volume": to_float(bar.get("v")),
                    "vwap": to_float(bar.get("vw")),
                    "trade_count": bar.get("n"),
                }
            )
        return bar_frame(rows)

    def corporate_actions(self, symbols: Mapping[str, str], start: date, end: date) -> pl.DataFrame:
        """Return splits and cash dividends with ex-dates in ``[start, end]``."""
        params: dict[str, str | int] = {
            "symbols": ",".join(symbols),
            "types": "forward_split,reverse_split,cash_dividend",
            "start": start.isoformat(),
            "end": end.isoformat(),
            "limit": 1000,
        }
        records: list[dict[str, object]] = []
        token: str | None = None
        while True:
            query = dict(params) | ({"page_token": token} if token else {})
            payload = json.loads(self._client.get("/v1/corporate-actions", query).body)
            groups = payload.get("corporate_actions")
            if not isinstance(groups, dict):
                raise ConnectorError("alpaca: corporate actions response has no 'corporate_actions' object")
            for kind in _SPLIT_TYPES:
                for item in groups.get(kind, []) or []:
                    new, old = to_float(item.get("new_rate")), to_float(item.get("old_rate"))
                    if not new or not old:
                        raise ConnectorError(f"alpaca: split without rates: {item!r}")
                    records.append(self._action(symbols, item, "split", split_ratio=new / old))
            for item in groups.get("cash_dividends", []) or []:
                records.append(
                    self._action(symbols, item, "cash_dividend", cash_amount=to_float(item.get("rate")))
                )
            token = payload.get("next_page_token")
            if not token:
                break
        return pl.DataFrame(
            records,
            schema={
                "instrument_id": pl.String,
                "action_type": pl.String,
                "ex_date": pl.Date,
                "source": pl.String,
                "available_at": pl.Datetime("us", "UTC"),
                "split_ratio": pl.Float64,
                "cash_amount": pl.Float64,
                "currency": pl.String,
            },
            orient="row",
        )

    def _action(
        self,
        symbols: Mapping[str, str],
        item: Mapping[str, object],
        action_type: str,
        *,
        split_ratio: float | None = None,
        cash_amount: float | None = None,
    ) -> dict[str, object]:
        ex_date = date.fromisoformat(str(item["ex_date"]))
        return {
            "instrument_id": symbols[str(item["symbol"])],
            "action_type": action_type,
            "ex_date": ex_date,
            "source": self.source,
            "available_at": at_local(ex_date, time(0, 0), NEW_YORK),
            "split_ratio": split_ratio,
            "cash_amount": cash_amount,
            "currency": "USD" if cash_amount is not None else None,
        }
