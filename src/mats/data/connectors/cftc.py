"""CFTC Commitments of Traders (legacy, futures only) through the public Socrata API.

Positions are as of the report date (normally Tuesday) but are published on Friday 15:30 ET, which is
the ``available_at`` (:func:`~mats.data.availability.cot_available_at`). Using the Tuesday date as the
availability time is a classic three-day look-ahead leak. The CFTC occasionally revises past reports
without vintages, so rows carry ``REVISION_RISK``.
"""

from __future__ import annotations

import json
import re
from datetime import date

import polars as pl

from mats.core.errors import ConnectorError
from mats.core.ids import series_id
from mats.core.time import utc_midnight
from mats.data.availability import cot_available_at
from mats.data.connectors.frames import observation_frame, to_float
from mats.data.connectors.http import HttpClient
from mats.data.flags import QualityFlag

BASE_URL = "https://publicreporting.cftc.gov/resource/"
LEGACY_FUTURES_ONLY = "6dca-aqww"
_PAGE = 50_000
_CODE = re.compile(r"^[0-9A-Z]{6}$")

# Store series name -> Socrata field(s); a tuple means long minus short.
FIELDS: dict[str, str | tuple[str, str]] = {
    "OPEN_INTEREST": "open_interest_all",
    "NONCOMM_LONG": "noncomm_positions_long_all",
    "NONCOMM_SHORT": "noncomm_positions_short_all",
    "NONCOMM_NET": ("noncomm_positions_long_all", "noncomm_positions_short_all"),
    "COMM_NET": ("comm_positions_long_all", "comm_positions_short_all"),
}


class CftcCotConnector:
    """Fetch legacy futures-only COT positions for selected contract market codes."""

    source = "cftc"

    def __init__(self, client: HttpClient, dataset: str = LEGACY_FUTURES_ONLY) -> None:
        """Use ``client`` (base URL :data:`BASE_URL`); ``dataset`` is the Socrata dataset id."""
        self._client = client
        self._dataset = dataset

    def positions(self, codes: list[str], start: date | None = None) -> pl.DataFrame:
        """Return one observation per report, code, and field in :data:`FIELDS`.

        Raises:
            ValueError: A contract code is malformed (guards the query string).
            ConnectorError: The response is not the documented JSON.
        """
        for code in codes:
            if not _CODE.match(code):
                raise ValueError(f"invalid CFTC contract market code {code!r}")
        quoted = ",".join(f"'{c}'" for c in codes)
        where = f"cftc_contract_market_code in({quoted})"
        if start is not None:
            where += f" AND report_date_as_yyyy_mm_dd >= '{start.isoformat()}T00:00:00'"
        records: list[dict[str, object]] = []
        offset = 0
        while True:
            params = {
                "$where": where,
                "$order": "report_date_as_yyyy_mm_dd,cftc_contract_market_code",
                "$limit": _PAGE,
                "$offset": offset,
            }
            page = json.loads(self._client.get(f"{self._dataset}.json", params).body)
            if not isinstance(page, list):
                raise ConnectorError(f"cftc: expected a JSON list, got {type(page).__name__}")
            records.extend(page)
            offset += len(page)
            if len(page) < _PAGE:
                break
        ids: list[str] = []
        events = []
        available = []
        values: list[float | None] = []
        for record in records:
            try:
                report = date.fromisoformat(str(record["report_date_as_yyyy_mm_dd"])[:10])
                code = str(record["cftc_contract_market_code"]).strip()
            except KeyError as exc:
                raise ConnectorError(f"cftc: record missing {exc}") from exc
            for name, field in FIELDS.items():
                if isinstance(field, tuple):
                    long_, short = to_float(record.get(field[0])), to_float(record.get(field[1]))
                    value = None if long_ is None or short is None else long_ - short
                else:
                    value = to_float(record.get(field))
                ids.append(series_id(f"COT:{code}:{name}"))
                events.append(utc_midnight(report))
                available.append(cot_available_at(report))
                values.append(value)
        return observation_frame(
            ids, events, available, values, source=self.source, quality_flags=int(QualityFlag.REVISION_RISK)
        )
