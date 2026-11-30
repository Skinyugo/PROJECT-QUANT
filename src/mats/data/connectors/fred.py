"""FRED/ALFRED: macro series with full vintage history.

ALFRED's real-time periods say when each value was first published, so the returned rows are written
with ``vintages=True``: a 2019 payroll revision becomes visible to backtests on its 2019 publication date,
not on the day we downloaded it. ``available_at`` adds the series' release time (or end of day when the
time is unknown) to the vintage date.

Note: for observations that predate ALFRED's coverage of a series, the first vintage date can be much
later than the original release. That makes those values late (safe), not early.
"""

from __future__ import annotations

import json
from datetime import date

import polars as pl

from mats.core.errors import ConnectorError
from mats.core.ids import series_id
from mats.core.time import utc_midnight
from mats.data.availability import ReleaseRule
from mats.data.connectors.frames import observation_frame, to_float
from mats.data.connectors.http import HttpClient

BASE_URL = "https://api.stlouisfed.org/fred/"
_PAGE = 100_000


class FredConnector:
    """Fetch every vintage of FRED series through the ALFRED real-time API."""

    source = "fred"

    def __init__(self, client: HttpClient, api_key: str) -> None:
        """Use ``client`` (base URL :data:`BASE_URL`) and a FRED API key."""
        self._client = client
        self._api_key = api_key

    def vintages(self, series: str, rule: ReleaseRule, start: date | None = None) -> pl.DataFrame:
        """Return all vintages of ``series`` as observation rows (write with ``vintages=True``).

        Args:
            series: FRED series id, e.g. ``PAYEMS``.
            rule: When a new vintage becomes usable on its publication date.
            start: Earliest observation date to request.

        Raises:
            ConnectorError: The response is not the documented JSON.
        """
        sid = series_id(f"FRED:{series}")
        event_times = []
        available = []
        values = []
        offset = 0
        while True:
            params: dict[str, str | int] = {
                "series_id": series,
                "api_key": self._api_key,
                "file_type": "json",
                "realtime_start": "1776-07-04",
                "realtime_end": "9999-12-31",
                "limit": _PAGE,
                "offset": offset,
            }
            if start is not None:
                params["observation_start"] = start.isoformat()
            payload = json.loads(self._client.get("series/observations", params).body)
            try:
                observations = payload["observations"]
                count = int(payload["count"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ConnectorError(f"fred: unexpected response for {series}: {exc}") from exc
            for item in observations:
                event_times.append(utc_midnight(date.fromisoformat(item["date"])))
                available.append(rule.available_at(date.fromisoformat(item["realtime_start"])))
                values.append(to_float(item["value"]))
            offset += len(observations)
            if not observations or offset >= count:
                break
        return observation_frame([sid] * len(values), event_times, available, values, source=self.source)
