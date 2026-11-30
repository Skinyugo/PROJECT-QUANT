"""DefiLlama: total stablecoin supply, a proxy for liquidity entering or leaving crypto.

Daily points are stamped 00:00 UTC; they are treated as available 24 hours later because the day they
summarize must finish first. DefiLlama backfills and re-attributes data without vintages, so rows carry
``REVISION_RISK``; use them for slow-moving context, and prefer collecting live snapshots going forward.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import polars as pl

from mats.core.errors import ConnectorError
from mats.core.ids import series_id
from mats.data.connectors.frames import observation_frame, to_float
from mats.data.connectors.http import HttpClient
from mats.data.flags import QualityFlag

BASE_URL = "https://stablecoins.llama.fi/"


class DefiLlamaConnector:
    """Fetch aggregate stablecoin supply."""

    source = "defillama"

    def __init__(self, client: HttpClient) -> None:
        """Use ``client`` with base URL :data:`BASE_URL`."""
        self._client = client

    def stablecoin_supply(self) -> pl.DataFrame:
        """Return total circulating stablecoin value in USD per day.

        Raises:
            ConnectorError: The response is not the documented list of daily points.
        """
        points = json.loads(self._client.get("stablecoincharts/all").body)
        if not isinstance(points, list):
            raise ConnectorError("defillama: expected a list of daily points")
        sid = series_id("DEFILLAMA:STABLECOIN_SUPPLY_USD")
        events: list[datetime] = []
        values: list[float | None] = []
        for point in points:
            try:
                stamp = datetime.fromtimestamp(int(point["date"]), tz=UTC)
                circulating = point["totalCirculatingUSD"]
            except (KeyError, TypeError, ValueError) as exc:
                raise ConnectorError(f"defillama: malformed point {point!r}: {exc}") from exc
            parts = [to_float(v) for v in circulating.values()]
            events.append(stamp)
            values.append(sum(p for p in parts if p is not None))
        return observation_frame(
            [sid] * len(events),
            events,
            [e + timedelta(days=1) for e in events],
            values,
            source=self.source,
            quality_flags=int(QualityFlag.REVISION_RISK),
        )
