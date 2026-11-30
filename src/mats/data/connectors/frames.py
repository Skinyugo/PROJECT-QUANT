"""Builders for store-ready frames, so every connector emits the same column types."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

import polars as pl

from mats.data.store.schema import UTC_DATETIME


def observation_frame(
    series_ids: Sequence[str],
    event_times: Sequence[datetime],
    available_ats: Sequence[datetime],
    values: Sequence[float | None],
    *,
    source: str,
    quality_flags: int = 0,
) -> pl.DataFrame:
    """Return an observations frame with the store's dtypes."""
    return pl.DataFrame(
        {
            "series_id": list(series_ids),
            "source": [source] * len(series_ids),
            "event_time": list(event_times),
            "available_at": list(available_ats),
            "value": list(values),
            "quality_flags": [quality_flags] * len(series_ids),
        },
        schema={
            "series_id": pl.String,
            "source": pl.String,
            "event_time": UTC_DATETIME,
            "available_at": UTC_DATETIME,
            "value": pl.Float64,
            "quality_flags": pl.Int32,
        },
    )


BAR_INPUT_SCHEMA: dict[str, pl.DataType] = {
    "instrument_id": pl.String(),
    "interval": pl.String(),
    "source": pl.String(),
    "event_time": UTC_DATETIME,
    "available_at": UTC_DATETIME,
    "open": pl.Float64(),
    "high": pl.Float64(),
    "low": pl.Float64(),
    "close": pl.Float64(),
    "volume": pl.Float64(),
    "vwap": pl.Float64(),
    "trade_count": pl.Int64(),
    "bid_close": pl.Float64(),
    "ask_close": pl.Float64(),
}


def bar_frame(rows: Sequence[dict[str, object]]) -> pl.DataFrame:
    """Return a bars frame from row dicts; absent optional fields become null."""
    return pl.DataFrame(
        [{column: row.get(column) for column in BAR_INPUT_SCHEMA} for row in rows],
        schema=BAR_INPUT_SCHEMA,
        orient="row",
    )


def to_float(value: object) -> float | None:
    """Parse vendor numbers: numbers, numeric strings, thousands separators, and '.'/'NA' as missing."""
    if value is None:
        return None
    if isinstance(value, int | float):
        return float(value)
    text = str(value).strip().replace(",", "")
    if text in ("", ".", "NA", "N/A", "null", "None", "--"):
        return None
    return float(text)
