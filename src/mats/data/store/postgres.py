"""PostgreSQL/TimescaleDB store. Same semantics as :class:`~mats.data.store.memory.MemoryStore`.

Writes take a per-table advisory lock so that concurrent ingestion processes cannot both assign the same
revision number. The session time zone is UTC, so timestamps round-trip as aware UTC datetimes.
"""

from __future__ import annotations

from datetime import datetime
from importlib.resources import files
from typing import Any

import polars as pl
import psycopg
from psycopg import sql

from mats.data.store.base import PointInTimeStore, Query
from mats.data.store.revisions import WriteResult
from mats.data.store.schema import TableSpec

_PG_ARRAY_TYPES = {pl.String(): "text[]", pl.Date(): "date[]"}


def _array_type(dtype: pl.DataType) -> str:
    if isinstance(dtype, pl.Datetime):
        return "timestamptz[]"
    return _PG_ARRAY_TYPES[dtype]


def migrate(conn: psycopg.Connection[Any]) -> list[str]:
    """Apply pending migrations in file-name order, each in its own transaction.

    Returns:
        The versions applied by this call (empty when the schema is current).
    """
    conn.execute(
        "CREATE TABLE IF NOT EXISTS schema_migrations "
        "(version text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())"
    )
    applied = {row[0] for row in conn.execute("SELECT version FROM schema_migrations").fetchall()}
    resources = sorted(
        (r for r in files("mats.data.store.migrations").iterdir() if r.name.endswith(".sql")),
        key=lambda r: r.name,
    )
    newly_applied: list[str] = []
    for resource in resources:
        version = resource.name.removesuffix(".sql")
        if version in applied:
            continue
        with conn.transaction():
            conn.execute(resource.read_text(encoding="utf-8"))
            conn.execute("INSERT INTO schema_migrations (version) VALUES (%s)", (version,))
        newly_applied.append(version)
    return newly_applied


class PostgresStore(PointInTimeStore):
    """Point-in-time store backed by PostgreSQL (TimescaleDB hypertables when available)."""

    def __init__(self, conninfo: str, *, schema: str | None = None) -> None:
        """Connect with autocommit; writes open explicit transactions.

        Args:
            conninfo: libpq connection string or URL.
            schema: Optional schema to create (if missing) and use for all tables, e.g. per test run.
        """
        self._conn: psycopg.Connection[Any] = psycopg.connect(
            conninfo, autocommit=True, options="-c TimeZone=UTC"
        )
        if schema is not None:
            self._conn.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(schema)))
            self._conn.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(schema)))

    def migrate(self) -> list[str]:
        """Apply pending schema migrations."""
        return migrate(self._conn)

    def close(self) -> None:
        """Close the connection."""
        self._conn.close()

    def write(
        self, spec: TableSpec, rows: pl.DataFrame, *, ingested_at: datetime, vintages: bool = False
    ) -> WriteResult:
        """Validate, plan revisions, and insert atomically under a per-table advisory lock."""
        with self._conn.transaction():
            self._conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (spec.name,))
            return super().write(spec, rows, ingested_at=ingested_at, vintages=vintages)

    def _rows_for_keys(self, spec: TableSpec, keys: pl.DataFrame) -> pl.DataFrame:
        aliases = [f"k{i}" for i in range(len(spec.key))]
        unnest_args = sql.SQL(", ").join(
            sql.SQL("%s::{}").format(sql.SQL(_array_type(spec.schema[column]))) for column in spec.key
        )
        join_on = sql.SQL(" AND ").join(
            sql.SQL("t.{} = k.{}").format(sql.Identifier(column), sql.Identifier(alias))
            for column, alias in zip(spec.key, aliases, strict=True)
        )
        query = sql.SQL(
            "SELECT {cols} FROM {table} t "
            "JOIN unnest({args}) AS k({aliases}) ON {join_on} "
            "ORDER BY {key}, t.revision"
        ).format(
            key=sql.SQL(", ").join(sql.SQL("t.{}").format(sql.Identifier(c)) for c in spec.key),
            cols=sql.SQL(", ").join(sql.SQL("t.{}").format(sql.Identifier(c)) for c in spec.stored_columns),
            table=sql.Identifier(spec.name),
            args=unnest_args,
            aliases=sql.SQL(", ").join(sql.Identifier(a) for a in aliases),
            join_on=join_on,
        )
        params = [keys[column].to_list() for column in spec.key]
        rows = self._conn.execute(query, params).fetchall()
        return pl.DataFrame(rows, schema=spec.schema, orient="row")

    def _insert(self, spec: TableSpec, rows: pl.DataFrame) -> None:
        statement = sql.SQL("COPY {} ({}) FROM STDIN").format(
            sql.Identifier(spec.name), sql.SQL(", ").join(sql.Identifier(c) for c in spec.stored_columns)
        )
        with self._conn.cursor() as cursor, cursor.copy(statement) as copy:
            for row in rows.select(spec.stored_columns).iter_rows():
                copy.write_row(row)

    def _select(self, query: Query) -> pl.DataFrame:
        spec = query.spec
        conditions: list[sql.Composable] = [sql.SQL("available_at <= %(as_of)s")]
        params: dict[str, Any] = {"as_of": query.as_of}
        for i, (column, allowed) in enumerate(query.match.items()):
            conditions.append(sql.SQL("{} = ANY(%({})s)").format(sql.Identifier(column), sql.SQL(f"m{i}")))
            params[f"m{i}"] = list(allowed)
        if query.source is not None:
            conditions.append(sql.SQL("source = %(source)s"))
            params["source"] = query.source
        if query.start is not None:
            conditions.append(sql.SQL("event_time >= %(start)s"))
            params["start"] = query.start
        if query.end is not None:
            conditions.append(sql.SQL("event_time <= %(end)s"))
            params["end"] = query.end
        key = sql.SQL(", ").join(sql.Identifier(c) for c in spec.key)
        statement = sql.SQL(
            "SELECT DISTINCT ON ({key}) {cols} FROM {table} WHERE {where} "
            "ORDER BY {key}, available_at DESC, revision DESC"
        ).format(
            key=key,
            cols=sql.SQL(", ").join(sql.Identifier(c) for c in spec.stored_columns),
            table=sql.Identifier(spec.name),
            where=sql.SQL(" AND ").join(conditions),
        )
        rows = self._conn.execute(statement, params).fetchall()
        return pl.DataFrame(rows, schema=spec.schema, orient="row")

    def all_rows(self, spec: TableSpec) -> pl.DataFrame:
        """Return every stored revision, sorted by key and revision."""
        statement = sql.SQL("SELECT {cols} FROM {table} ORDER BY {key}, revision").format(
            cols=sql.SQL(", ").join(sql.Identifier(c) for c in spec.stored_columns),
            table=sql.Identifier(spec.name),
            key=sql.SQL(", ").join(sql.Identifier(c) for c in spec.key),
        )
        rows = self._conn.execute(statement).fetchall()
        return pl.DataFrame(rows, schema=spec.schema, orient="row")
