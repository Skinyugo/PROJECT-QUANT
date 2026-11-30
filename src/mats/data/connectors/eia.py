"""EIA API v2: weekly petroleum inventories and daily oil prices.

* Weekly stocks (e.g. ``WCESTUS1`` crude ex-SPR, ``W_EPC0_SAX_YCUOK_MBBL`` Cushing) become available with
  the Weekly Petroleum Status Report (:func:`~mats.data.availability.eia_wpsr_available_at`).
* Daily NYMEX settlements by position (``RCLC1``..``RCLC4``) and spot prices (``RWTC``, ``RBRTE``) are
  published by EIA on a weekly schedule, so they use the conservative
  :func:`~mats.data.availability.weekly_wednesday_release`.

EIA publishes no vintages through this API; rows carry ``REVISION_RISK``.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import date, datetime

import polars as pl

from mats.core.errors import ConnectorError
from mats.core.ids import series_id
from mats.core.time import utc_midnight
from mats.data.availability import eia_wpsr_available_at, weekly_wednesday_release
from mats.data.calendars.registry import get_calendar
from mats.data.connectors.frames import observation_frame, to_float
from mats.data.connectors.http import HttpClient
from mats.data.flags import QualityFlag

BASE_URL = "https://api.eia.gov/v2/"
_PAGE = 5000
WEEKLY_STOCKS_ROUTE = "petroleum/stoc/wstk"
FUTURES_ROUTE = "petroleum/pri/fut"
SPOT_ROUTE = "petroleum/pri/spt"


class EiaConnector:
    """Fetch EIA series as observation rows."""

    source = "eia"

    def __init__(self, client: HttpClient, api_key: str) -> None:
        """Use ``client`` (base URL :data:`BASE_URL`) and an EIA API key."""
        self._client = client
        self._api_key = api_key

    def _rows(self, route: str, series: str, frequency: str, start: date | None) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        offset = 0
        while True:
            params: dict[str, str | int] = {
                "api_key": self._api_key,
                "frequency": frequency,
                "data[0]": "value",
                "facets[series][]": series,
                "sort[0][column]": "period",
                "sort[0][direction]": "asc",
                "offset": offset,
                "length": _PAGE,
            }
            if start is not None:
                params["start"] = start.isoformat()
            payload = json.loads(self._client.get(f"{route}/data/", params).body)
            try:
                page = payload["response"]["data"]
                total = int(payload["response"]["total"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ConnectorError(f"eia: unexpected response for {series}: {exc}") from exc
            rows.extend(page)
            offset += len(page)
            if not page or offset >= total:
                return rows

    def _frame(
        self,
        series: str,
        rows: list[dict[str, object]],
        event_time: Callable[[date], datetime],
        available_at: Callable[[date], datetime],
    ) -> pl.DataFrame:
        sid = series_id(f"EIA:{series}")
        periods = [date.fromisoformat(str(r["period"])) for r in rows]
        return observation_frame(
            [sid] * len(rows),
            [event_time(p) for p in periods],
            [available_at(p) for p in periods],
            [to_float(r.get("value")) for r in rows],
            source=self.source,
            quality_flags=int(QualityFlag.REVISION_RISK),
        )

    def weekly_stocks(self, series: str, start: date | None = None) -> pl.DataFrame:
        """Return a weekly inventory series; ``event_time`` is the week-ending Friday (00:00 UTC)."""
        rows = self._rows(WEEKLY_STOCKS_ROUTE, series, "weekly", start)
        return self._frame(series, rows, utc_midnight, eia_wpsr_available_at)

    def futures_settlements(self, series: str, start: date | None = None) -> pl.DataFrame:
        """Return a positional NYMEX settlement series (``RCLC1``..``RCLC4``) stamped at 14:30 ET."""
        calendar = get_calendar("CME_ENERGY")
        rows = self._rows(FUTURES_ROUTE, series, "daily", start)
        return self._frame(series, rows, calendar.session_close, weekly_wednesday_release)

    def spot_prices(self, series: str, start: date | None = None) -> pl.DataFrame:
        """Return a daily spot price series (``RWTC``, ``RBRTE``) stamped at 00:00 UTC of its date."""
        rows = self._rows(SPOT_ROUTE, series, "daily", start)
        return self._frame(series, rows, utc_midnight, weekly_wednesday_release)
