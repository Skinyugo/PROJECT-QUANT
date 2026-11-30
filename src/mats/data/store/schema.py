"""Table definitions for the point-in-time store and validation of incoming rows.

Three fact tables share one model: a natural key, ``available_at`` (when our live pipeline would have had
the row), ``revision`` (0 for the first value, +1 per correction), ``quality_flags``, and ``ingested_at``.
Missing values are null; NaN is converted to null on the way in so equality checks stay well defined.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from mats.core.errors import DataError

UTC_DATETIME = pl.Datetime("us", "UTC")


@dataclass(frozen=True)
class TableSpec:
    """Columns and invariants of one fact table."""

    name: str
    key: tuple[str, ...]
    values: tuple[str, ...]
    required: tuple[str, ...]  # must be present and non-null in incoming rows
    schema: dict[str, pl.DataType]
    available_not_before_event: bool  # bars cannot be known before they end; scheduled events can

    @property
    def stored_columns(self) -> list[str]:
        """Column order used for storage and query results."""
        return list(self.schema)

    def empty(self) -> pl.DataFrame:
        """Return an empty frame with the stored schema."""
        return pl.DataFrame(schema=self.schema)


BARS = TableSpec(
    name="bars",
    key=("instrument_id", "interval", "source", "event_time"),
    values=("open", "high", "low", "close", "volume", "vwap", "trade_count", "bid_close", "ask_close"),
    required=(
        "instrument_id",
        "interval",
        "source",
        "event_time",
        "available_at",
        "open",
        "high",
        "low",
        "close",
    ),
    schema={
        "instrument_id": pl.String(),
        "interval": pl.String(),
        "source": pl.String(),
        "event_time": UTC_DATETIME,
        "available_at": UTC_DATETIME,
        "revision": pl.Int32(),
        "open": pl.Float64(),
        "high": pl.Float64(),
        "low": pl.Float64(),
        "close": pl.Float64(),
        "volume": pl.Float64(),
        "vwap": pl.Float64(),
        "trade_count": pl.Int64(),
        "bid_close": pl.Float64(),
        "ask_close": pl.Float64(),
        "quality_flags": pl.Int32(),
        "ingested_at": UTC_DATETIME,
    },
    available_not_before_event=True,
)

OBSERVATIONS = TableSpec(
    name="observations",
    key=("series_id", "source", "event_time"),
    values=("value",),
    required=("series_id", "source", "event_time", "available_at"),
    schema={
        "series_id": pl.String(),
        "source": pl.String(),
        "event_time": UTC_DATETIME,
        "available_at": UTC_DATETIME,
        "revision": pl.Int32(),
        "value": pl.Float64(),
        "quality_flags": pl.Int32(),
        "ingested_at": UTC_DATETIME,
    },
    available_not_before_event=False,
)

CORPORATE_ACTIONS = TableSpec(
    name="corporate_actions",
    key=("instrument_id", "action_type", "ex_date", "source"),
    values=("split_ratio", "cash_amount", "currency"),
    required=("instrument_id", "action_type", "ex_date", "source", "available_at"),
    schema={
        "instrument_id": pl.String(),
        "action_type": pl.String(),
        "ex_date": pl.Date(),
        "source": pl.String(),
        "available_at": UTC_DATETIME,
        "revision": pl.Int32(),
        "split_ratio": pl.Float64(),
        "cash_amount": pl.Float64(),
        "currency": pl.String(),
        "quality_flags": pl.Int32(),
        "ingested_at": UTC_DATETIME,
    },
    available_not_before_event=False,
)

ACTION_TYPES = frozenset({"split", "cash_dividend"})


def _check_timezones(df: pl.DataFrame, spec: TableSpec) -> None:
    for column, dtype in spec.schema.items():
        if dtype == UTC_DATETIME and column in df.columns:
            actual = df.schema[column]
            if not isinstance(actual, pl.Datetime) or actual.time_zone is None:
                raise DataError(f"{spec.name}.{column} must be timezone-aware UTC, got {actual}")


def normalize_incoming(df: pl.DataFrame, spec: TableSpec, *, vintages: bool = False) -> pl.DataFrame:
    """Validate incoming rows and return them in stored column order, without revision bookkeeping.

    ``revision`` and ``ingested_at`` are assigned by the store; ``quality_flags`` defaults to 0.

    Args:
        df: Incoming rows.
        spec: Table definition.
        vintages: Rows are source-published vintages, so one key may appear once per ``available_at``.

    Raises:
        DataError: Missing or null required columns, naive timestamps, duplicate keys (or duplicate
            key-vintage pairs), bars available before they end, or unknown corporate-action types.
    """
    missing = [c for c in spec.required if c not in df.columns]
    if missing:
        raise DataError(f"{spec.name}: missing required columns {missing}")
    _check_timezones(df, spec)
    frame = df
    for column, dtype in spec.schema.items():
        if column in ("revision", "ingested_at"):
            continue
        if column not in frame.columns:
            default = 0 if column == "quality_flags" else None
            frame = frame.with_columns(pl.lit(default, dtype=dtype).alias(column))
        else:
            frame = frame.with_columns(pl.col(column).cast(dtype, strict=True))
    float_columns = [c for c, t in spec.schema.items() if t == pl.Float64() and c in frame.columns]
    frame = frame.with_columns([pl.col(c).fill_nan(None) for c in float_columns])
    nulls = [c for c in spec.required if frame[c].null_count()]
    if nulls:
        raise DataError(f"{spec.name}: null values in required columns {nulls}")
    unique_columns = [*spec.key, "available_at"] if vintages else list(spec.key)
    duplicates = frame.select(unique_columns).is_duplicated()
    if duplicates.any():
        sample = frame.filter(duplicates).select(unique_columns).head(3).to_dicts()
        raise DataError(f"{spec.name}: duplicate keys in one batch, e.g. {sample}")
    if spec.available_not_before_event:
        early = frame.filter(pl.col("available_at") < pl.col("event_time"))
        if early.height:
            raise DataError(f"{spec.name}: {early.height} rows are available before they end")
    if spec is CORPORATE_ACTIONS:
        unknown = set(frame["action_type"].unique().to_list()) - ACTION_TYPES
        if unknown:
            raise DataError(f"corporate_actions: unknown action types {sorted(unknown)}")
    columns = [c for c in spec.stored_columns if c not in ("revision", "ingested_at")]
    return frame.select(columns)
