"""Cboe volatility index history (VIX, VIX9D, VIX3M, VIX6M) from Cboe's public daily CSV files.

The index closes 15 minutes after the NYSE close (``event_time``: 16:15 ET, 13:15 ET on half days). When
the CSV is refreshed is not documented, so values are treated as available at 09:00 ET on the next calendar
day: a decision at 16:30 ET uses the previous day's close, which is what a pipeline polling these files
would actually have. Rows carry ``REVISION_RISK``.

The files also contain rows for US market holidays (seen live for Thanksgiving and 4 July), computed during
Cboe's extended trading-hours sessions. They are kept, stamped 16:15 ET, and flagged ``OFF_SESSION`` so that
features built on NYSE sessions can exclude them.
"""

from __future__ import annotations

import csv
import io
from datetime import date, datetime, time, timedelta

import polars as pl

from mats.core.errors import ConfigError, ConnectorError
from mats.core.ids import series_id
from mats.core.time import NEW_YORK, at_local
from mats.data.calendars.markets import UsEquityCalendar
from mats.data.connectors.frames import observation_frame, to_float
from mats.data.connectors.http import HttpClient
from mats.data.flags import QualityFlag

BASE_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/"
INDICES = ("VIX", "VIX9D", "VIX3M", "VIX6M")
_CLOSE = time(16, 15)
_AFTER_NYSE_CLOSE = timedelta(minutes=15)
_AVAILABLE = time(9, 0)


def _parse_date(text: str) -> date:
    return datetime.strptime(text.strip(), "%m/%d/%Y").date()  # noqa: DTZ007 - a calendar date, no time


class CboeIndexConnector:
    """Fetch the daily close history of one Cboe index."""

    source = "cboe"

    def __init__(self, client: HttpClient) -> None:
        """Use ``client`` with base URL :data:`BASE_URL`."""
        self._client = client
        self._nyse = UsEquityCalendar()

    def history(self, index: str) -> pl.DataFrame:
        """Return the close of ``index`` for every day in Cboe's history file.

        Raises:
            ValueError: Unknown index.
            ConnectorError: The CSV lacks ``DATE`` or ``CLOSE`` columns.
        """
        if index not in INDICES:
            raise ValueError(f"unsupported Cboe index {index!r}; supported: {INDICES}")
        text = self._client.get(f"{index}_History.csv").body.decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(text))
        columns = {c.strip().upper(): c for c in (reader.fieldnames or [])}
        if "DATE" not in columns or "CLOSE" not in columns:
            raise ConnectorError(f"cboe: {index} CSV has columns {reader.fieldnames}, need DATE and CLOSE")
        sid = series_id(f"CBOE:{index}")
        days: list[date] = []
        closes: list[float | None] = []
        for row in reader:
            if row[columns["DATE"]].strip():
                days.append(_parse_date(row[columns["DATE"]]))
                closes.append(to_float(row[columns["CLOSE"]]))
        events, flags = zip(*(self._stamp(d) for d in days), strict=True) if days else ((), ())
        frame = observation_frame(
            [sid] * len(days),
            list(events),
            [at_local(d + timedelta(days=1), _AVAILABLE, NEW_YORK) for d in days],
            closes,
            source=self.source,
        )
        return frame.with_columns(pl.Series("quality_flags", list(flags), dtype=pl.Int32))

    def _stamp(self, day: date) -> tuple[datetime, int]:
        """Return one row's close time and flags; days outside the NYSE calendar's range stay unflagged."""
        flags = int(QualityFlag.REVISION_RISK)
        try:
            in_session = self._nyse.is_session(day)
        except ConfigError:  # before 1993 or beyond the calendar's horizon: keep the default stamp
            return at_local(day, _CLOSE, NEW_YORK), flags
        if in_session:
            return self._nyse.session_close(day) + _AFTER_NYSE_CLOSE, flags
        return at_local(day, _CLOSE, NEW_YORK), flags | int(QualityFlag.OFF_SESSION)
