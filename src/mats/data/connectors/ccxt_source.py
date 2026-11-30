"""Crypto exchanges through CCXT: OHLCV bars and perpetual funding-rate history.

CCXT stamps candles at their start; ``event_time`` is start plus the timeframe, and candles still in
progress are dropped. Exchange choice matters for reachability: Binance and Bybit reject US IP addresses
(this matters for US-hosted servers, not for users in Kenya), while Coinbase and Kraken serve public data
from the US. Raw responses are archived as JSON.

Funding rates are stored for analytics only; perpetual trading is disabled by default (see the design doc).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

import polars as pl

from mats.core.clock import Clock, SystemClock
from mats.core.errors import ConnectorError
from mats.core.ids import series_id
from mats.core.time import ensure_utc
from mats.data.connectors.frames import bar_frame, observation_frame, to_float
from mats.data.store.archive import RawArchive

TIMEFRAMES = {"1h": timedelta(hours=1), "1d": timedelta(days=1)}
BAR_LATENCY = timedelta(minutes=2)
FUNDING_LATENCY = timedelta(minutes=1)


class Exchange(Protocol):
    """The subset of a ``ccxt.Exchange`` this connector uses."""

    id: str

    def fetch_ohlcv(
        self, symbol: str, timeframe: str, since: int | None, limit: int | None
    ) -> list[list[Any]]:
        """Return ``[[ms, open, high, low, close, volume], ...]``."""
        ...

    def fetch_funding_rate_history(
        self, symbol: str, since: int | None, limit: int | None
    ) -> list[dict[str, Any]]:
        """Return funding entries with ``timestamp`` (ms) and ``fundingRate``."""
        ...


def make_exchange(exchange_id: str, *, trust_env: bool = True) -> Exchange:
    """Create a rate-limited public CCXT client (no API keys: market data only).

    Args:
        exchange_id: CCXT exchange id, e.g. ``coinbase``.
        trust_env: Honor ``HTTPS_PROXY`` and CA-bundle environment variables. CCXT ignores them by
            default, which silently bypasses corporate or sandbox proxies.
    """
    import ccxt  # noqa: PLC0415 - heavy import, only needed when an exchange is actually used

    factory = getattr(ccxt, exchange_id, None)
    if factory is None:
        raise ConnectorError(f"ccxt has no exchange {exchange_id!r}")
    client: Any = factory({"enableRateLimit": True, "trust_env": trust_env})
    # CCXT derives the requests session flag before applying constructor config, so set it directly.
    client.requests_trust_env = trust_env
    client.session.trust_env = trust_env
    exchange: Exchange = client
    return exchange


def _ms(ts: datetime) -> int:
    return int(ensure_utc(ts).timestamp() * 1000)


def _from_ms(ms: int) -> datetime:
    return datetime.fromtimestamp(ms / 1000, tz=UTC)


class CcxtConnector:
    """Fetch public market data from one exchange."""

    def __init__(
        self,
        exchange: Exchange,
        *,
        archive: RawArchive | None = None,
        clock: Clock | None = None,
        page: int = 1000,
    ) -> None:
        """Wrap an exchange client; the store ``source`` is the exchange id (e.g. ``coinbase``)."""
        self._exchange = exchange
        self._archive = archive
        self._clock = clock or SystemClock()
        self._page = page
        self.source = exchange.id

    def _archive_payload(self, kind: str, request: dict[str, Any], payload: Any) -> None:
        if self._archive is not None:
            self._archive.put(
                self.source, {"kind": kind, **request}, json.dumps(payload).encode(), self._clock.now()
            )

    def ohlcv(
        self, symbol: str, instrument_id: str, timeframe: str, start: datetime, end: datetime
    ) -> pl.DataFrame:
        """Return completed candles starting in ``[start, end)``.

        Raises:
            ValueError: Unsupported timeframe.
            ConnectorError: A malformed candle.
        """
        if timeframe not in TIMEFRAMES:
            raise ValueError(f"timeframe must be one of {sorted(TIMEFRAMES)}")
        step = TIMEFRAMES[timeframe]
        now = self._clock.now()
        since, stop = _ms(start), _ms(end)
        rows: list[dict[str, object]] = []
        while since < stop:
            batch = self._exchange.fetch_ohlcv(symbol, timeframe, since, self._page)
            self._archive_payload("ohlcv", {"symbol": symbol, "timeframe": timeframe, "since": since}, batch)
            if not batch:
                break
            for candle in batch:
                if len(candle) < 6:
                    raise ConnectorError(f"{self.source}: malformed candle {candle!r}")
                opened = int(candle[0])
                if opened >= stop:
                    continue
                bar_end = _from_ms(opened) + step
                if bar_end > now:
                    continue
                rows.append(
                    {
                        "instrument_id": instrument_id,
                        "interval": timeframe,
                        "source": self.source,
                        "event_time": bar_end,
                        "available_at": bar_end + BAR_LATENCY,
                        "open": to_float(candle[1]),
                        "high": to_float(candle[2]),
                        "low": to_float(candle[3]),
                        "close": to_float(candle[4]),
                        "volume": to_float(candle[5]),
                    }
                )
            last_open = int(batch[-1][0])
            if last_open < since:
                break
            since = last_open + int(step.total_seconds() * 1000)
        frame = bar_frame(rows)
        return frame.unique(subset=["event_time"], keep="last").sort("event_time") if rows else frame

    def funding_rates(self, symbol: str, start: datetime) -> pl.DataFrame:
        """Return realized funding rates since ``start`` as observations ``FUNDING:<EXCHANGE>:<symbol>``."""
        sid = series_id(f"FUNDING:{self.source.upper()}:{symbol}")
        since = _ms(start)
        events: list[datetime] = []
        values: list[float | None] = []
        while True:
            batch = self._exchange.fetch_funding_rate_history(symbol, since, self._page)
            self._archive_payload("funding", {"symbol": symbol, "since": since}, batch)
            fresh = [e for e in batch if int(e["timestamp"]) >= since]
            if not fresh:
                break
            for entry in fresh:
                events.append(_from_ms(int(entry["timestamp"])))
                values.append(to_float(entry.get("fundingRate")))
            since = int(fresh[-1]["timestamp"]) + 1
            if len(batch) < self._page:
                break
        unique = dict(zip(events, values, strict=True))
        times = sorted(unique)
        return observation_frame(
            [sid] * len(times),
            times,
            [t + FUNDING_LATENCY for t in times],
            [unique[t] for t in times],
            source=self.source,
        )
