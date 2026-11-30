"""Backend-independent point-in-time store interface.

Writes go through validation and the shared revision planner. Reads always take an ``as_of`` instant and
return, per key, the latest revision whose ``available_at`` is at or before it. There is no read path
without ``as_of``: code that wants "everything" must say which instant it is standing at.
"""

from __future__ import annotations

import abc
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

import polars as pl

from mats.core.errors import DataError
from mats.core.time import ensure_utc
from mats.data.store.revisions import WriteResult, plan_writes
from mats.data.store.schema import BARS, CORPORATE_ACTIONS, OBSERVATIONS, TableSpec, normalize_incoming

ALL_TABLES: tuple[TableSpec, ...] = (BARS, OBSERVATIONS, CORPORATE_ACTIONS)


@dataclass(frozen=True)
class Query:
    """A point-in-time read: which rows, standing at which instant."""

    spec: TableSpec
    as_of: datetime
    match: dict[str, tuple[str, ...]]  # column -> allowed values (entity ids, interval)
    source: str | None = None
    start: datetime | None = None  # inclusive bound on event_time
    end: datetime | None = None  # inclusive bound on event_time


class PointInTimeStore(abc.ABC):
    """Common write/read logic; backends implement storage and selection."""

    # -- backend hooks -------------------------------------------------------------------------------
    @abc.abstractmethod
    def _rows_for_keys(self, spec: TableSpec, keys: pl.DataFrame) -> pl.DataFrame:
        """Return every stored revision of each of ``keys`` (any availability)."""

    @abc.abstractmethod
    def _insert(self, spec: TableSpec, rows: pl.DataFrame) -> None:
        """Persist rows produced by the revision planner."""

    @abc.abstractmethod
    def _select(self, query: Query) -> pl.DataFrame:
        """Return the as-of rows for ``query`` in stored column order, sorted by key."""

    @abc.abstractmethod
    def all_rows(self, spec: TableSpec) -> pl.DataFrame:
        """Return every stored revision of a table (snapshots and audits only, never features)."""

    # -- writes ---------------------------------------------------------------------------------------
    def write(
        self, spec: TableSpec, rows: pl.DataFrame, *, ingested_at: datetime, vintages: bool = False
    ) -> WriteResult:
        """Validate and store ``rows``, assigning revisions.

        Args:
            spec: Target table.
            rows: Incoming rows.
            ingested_at: When the batch was received.
            vintages: The source publishes trustworthy vintage timestamps (ALFRED); keep each row's
                ``available_at`` instead of treating changed values as late corrections. Never use this
                for sources that only expose their latest values.

        Raises:
            DataError: The rows fail validation; nothing is written.
        """
        incoming = normalize_incoming(rows, spec, vintages=vintages)
        if incoming.is_empty():
            return WriteResult(spec.name, 0, 0, 0)
        existing = self._rows_for_keys(spec, incoming.select(spec.key).unique())
        planned, result = plan_writes(incoming, existing, spec, ingested_at, vintages=vintages)
        if planned.height:
            self._insert(spec, planned)
        return result

    def write_bars(self, rows: pl.DataFrame, *, ingested_at: datetime) -> WriteResult:
        """Store price bars."""
        return self.write(BARS, rows, ingested_at=ingested_at)

    def write_observations(
        self, rows: pl.DataFrame, *, ingested_at: datetime, vintages: bool = False
    ) -> WriteResult:
        """Store scalar observations (macro, positioning, funding, inventories); see :meth:`write`."""
        return self.write(OBSERVATIONS, rows, ingested_at=ingested_at, vintages=vintages)

    def write_corporate_actions(self, rows: pl.DataFrame, *, ingested_at: datetime) -> WriteResult:
        """Store splits and dividends."""
        return self.write(CORPORATE_ACTIONS, rows, ingested_at=ingested_at)

    # -- reads ----------------------------------------------------------------------------------------
    def bars_as_of(
        self,
        as_of: datetime,
        *,
        instrument_ids: Sequence[str],
        interval: str,
        source: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> pl.DataFrame:
        """Return bars known at ``as_of``.

        Raises:
            DataError: ``source`` is omitted and an instrument has bars from more than one source.
        """
        query = Query(
            BARS,
            ensure_utc(as_of),
            {"instrument_id": tuple(instrument_ids), "interval": (interval,)},
            source,
            _opt_utc(start),
            _opt_utc(end),
        )
        return self._checked(query, entity="instrument_id")

    def observations_as_of(
        self,
        as_of: datetime,
        *,
        series_ids: Sequence[str],
        source: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> pl.DataFrame:
        """Return observations known at ``as_of`` (latest known vintage per period).

        Raises:
            DataError: ``source`` is omitted and a series has values from more than one source.
        """
        query = Query(
            OBSERVATIONS,
            ensure_utc(as_of),
            {"series_id": tuple(series_ids)},
            source,
            _opt_utc(start),
            _opt_utc(end),
        )
        return self._checked(query, entity="series_id")

    def corporate_actions_as_of(
        self, as_of: datetime, *, instrument_ids: Sequence[str], source: str | None = None
    ) -> pl.DataFrame:
        """Return corporate actions announced at or before ``as_of``, including future ex-dates.

        Raises:
            DataError: ``source`` is omitted and an instrument has actions from more than one source.
        """
        query = Query(CORPORATE_ACTIONS, ensure_utc(as_of), {"instrument_id": tuple(instrument_ids)}, source)
        return self._checked(query, entity="instrument_id")

    def _checked(self, query: Query, entity: str) -> pl.DataFrame:
        result = self._select(query)
        if query.source is None and not result.is_empty():
            counts = result.group_by(entity).agg(pl.col("source").n_unique().alias("n"))
            ambiguous = counts.filter(pl.col("n") > 1)[entity].to_list()
            if ambiguous:
                raise DataError(f"{query.spec.name}: several sources for {ambiguous}; pass source=")
        return result


def _opt_utc(ts: datetime | None) -> datetime | None:
    return None if ts is None else ensure_utc(ts)
