"""OANDA v20 REST: FX candles with bid, ask, and mid prices.

Candles are stamped at their *start*; ``event_time`` is start plus one hour for ``H1``. Only candles OANDA
marks ``complete`` are kept. Mid prices form the bar; bid and ask closes are stored for spread and cost
estimates. Volume is OANDA's tick count, not traded notional. The practice endpoint serves the same prices
as live, so research uses it; this connector never talks to OANDA's trading endpoints.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta

import polars as pl

from mats.core.errors import ConnectorError
from mats.core.time import ensure_utc, parse_utc
from mats.data.connectors.frames import bar_frame, to_float
from mats.data.connectors.http import HttpClient

PRACTICE_URL = "https://api-fxpractice.oanda.com"
H1_LATENCY = timedelta(minutes=1)
_MAX_CANDLES = 5000


def auth_headers(token: str) -> dict[str, str]:
    """Bearer-token header for :class:`HttpClient` (never archived)."""
    return {"Authorization": f"Bearer {token}"}


class OandaConnector:
    """Fetch hourly FX candles."""

    source = "oanda"

    def __init__(self, client: HttpClient) -> None:
        """Use ``client`` (base URL :data:`PRACTICE_URL`, auth header set)."""
        self._client = client

    def hourly_candles(
        self, instrument: str, instrument_id: str, start: datetime, end: datetime
    ) -> pl.DataFrame:
        """Return complete ``H1`` candles starting in ``[start, end)``, fetched in 5000-candle windows.

        Raises:
            ConnectorError: The response lacks ``candles`` or a candle lacks prices.
        """
        rows: list[dict[str, object]] = []
        window_start = ensure_utc(start)
        stop = ensure_utc(end)
        while window_start < stop:
            window_end = min(window_start + timedelta(hours=_MAX_CANDLES), stop)
            params = {
                "granularity": "H1",
                "price": "MBA",
                "from": window_start.isoformat(),
                "to": window_end.isoformat(),
            }
            payload = json.loads(self._client.get(f"/v3/instruments/{instrument}/candles", params).body)
            if "candles" not in payload:
                raise ConnectorError(f"oanda: no 'candles' in response for {instrument}")
            for candle in payload["candles"]:
                if not candle.get("complete"):
                    continue
                try:
                    mid, bid, ask = candle["mid"], candle["bid"], candle["ask"]
                except KeyError as exc:
                    raise ConnectorError(f"oanda: candle without {exc} prices") from exc
                bar_end = parse_utc(str(candle["time"])) + timedelta(hours=1)
                rows.append(
                    {
                        "instrument_id": instrument_id,
                        "interval": "1h",
                        "source": self.source,
                        "event_time": bar_end,
                        "available_at": bar_end + H1_LATENCY,
                        "open": to_float(mid["o"]),
                        "high": to_float(mid["h"]),
                        "low": to_float(mid["l"]),
                        "close": to_float(mid["c"]),
                        "volume": to_float(candle.get("volume")),
                        "bid_close": to_float(bid["c"]),
                        "ask_close": to_float(ask["c"]),
                    }
                )
            window_start = window_end
        frame = bar_frame(rows)
        return frame.unique(subset=["event_time"], keep="last").sort("event_time") if rows else frame
