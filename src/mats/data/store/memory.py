"""In-memory store with Parquet persistence, for research, tests, and single-machine use."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from mats.core.errors import DataError
from mats.data.store.base import ALL_TABLES, PointInTimeStore, Query
from mats.data.store.revisions import select_as_of
from mats.data.store.schema import UTC_DATETIME, TableSpec


class MemoryStore(PointInTimeStore):
    """Holds every revision of every table in polars frames."""

    def __init__(self) -> None:
        """Create an empty store."""
        self._tables: dict[str, pl.DataFrame] = {spec.name: spec.empty() for spec in ALL_TABLES}

    def _rows_for_keys(self, spec: TableSpec, keys: pl.DataFrame) -> pl.DataFrame:
        existing = self._tables[spec.name]
        if existing.is_empty():
            return existing
        return existing.join(keys, on=list(spec.key), how="semi")

    def _insert(self, spec: TableSpec, rows: pl.DataFrame) -> None:
        self._tables[spec.name] = pl.concat([self._tables[spec.name], rows.select(spec.stored_columns)])

    def _select(self, query: Query) -> pl.DataFrame:
        frame = self._tables[query.spec.name]
        for column, allowed in query.match.items():
            frame = frame.filter(pl.col(column).is_in(list(allowed)))
        if query.source is not None:
            frame = frame.filter(pl.col("source") == query.source)
        if query.start is not None:
            frame = frame.filter(pl.col("event_time") >= pl.lit(query.start, dtype=UTC_DATETIME))
        if query.end is not None:
            frame = frame.filter(pl.col("event_time") <= pl.lit(query.end, dtype=UTC_DATETIME))
        return select_as_of(frame, query.spec, query.as_of).sort(list(query.spec.key))

    def all_rows(self, spec: TableSpec) -> pl.DataFrame:
        """Return every stored revision, sorted by key and revision."""
        return self._tables[spec.name].sort([*spec.key, "revision"])

    def save(self, directory: Path) -> None:
        """Write each table to ``directory/<table>.parquet``."""
        directory.mkdir(parents=True, exist_ok=True)
        for spec in ALL_TABLES:
            self.all_rows(spec).write_parquet(directory / f"{spec.name}.parquet")

    @classmethod
    def load(cls, directory: Path) -> MemoryStore:
        """Load tables written by :meth:`save`; missing tables load empty.

        Raises:
            DataError: A file's schema differs from the table definition.
        """
        store = cls()
        for spec in ALL_TABLES:
            path = directory / f"{spec.name}.parquet"
            if not path.exists():
                continue
            frame = pl.read_parquet(path)
            if dict(frame.schema) != spec.schema:
                raise DataError(f"{path}: schema {dict(frame.schema)} does not match {spec.name}")
            store._tables[spec.name] = frame
        return store
