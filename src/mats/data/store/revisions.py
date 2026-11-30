"""Revision planning shared by every store backend, so all backends version data identically.

Two write modes:

**Corrections mode** (default; market data and sources without vintage history):

* A key never seen before is stored as revision 0 with the incoming ``available_at``.
* A key whose latest stored values equal the incoming values is skipped (re-ingestion is idempotent).
* A key whose values changed is stored as ``latest revision + 1`` with ``available_at`` raised to at least
  ``ingested_at`` and the ``REVISED`` flag set. A correction is only knowable from when we received it, so
  it never becomes visible to an earlier ``as_of``.

**Vintage mode** (only for sources that publish trustworthy vintage timestamps, such as ALFRED):

* Each incoming row is one vintage of its key, published at its own ``available_at``; that time is kept.
* A vintage already stored with equal values is skipped.
* A vintage already stored with different values is a correction of that vintage and is treated as in
  corrections mode (visible from ``ingested_at``).
* Revision numbers count insertions per key; ``as_of`` orders by ``(available_at, revision)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from functools import reduce

import polars as pl

from mats.core.time import ensure_utc
from mats.data.flags import QualityFlag
from mats.data.store.schema import UTC_DATETIME, TableSpec

_REVISED = int(QualityFlag.REVISED)


@dataclass(frozen=True)
class WriteResult:
    """Outcome of one write call."""

    table: str
    received: int
    new: int
    revised: int

    @property
    def unchanged(self) -> int:
        """Rows skipped because the stored values were identical."""
        return self.received - self.new - self.revised


def latest_revisions(all_rows: pl.DataFrame, spec: TableSpec) -> pl.DataFrame:
    """Return the highest revision of each key, regardless of availability."""
    if all_rows.is_empty():
        return all_rows
    return all_rows.sort([*spec.key, "revision"]).unique(
        subset=list(spec.key), keep="last", maintain_order=True
    )


def _unchanged(spec: TableSpec) -> pl.Expr:
    return reduce(
        lambda acc, expr: acc & expr, [pl.col(v).eq_missing(pl.col(f"__old_{v}")) for v in spec.values]
    )


def _old_columns(frame: pl.DataFrame, spec: TableSpec, extra: tuple[str, ...] = ()) -> pl.DataFrame:
    return frame.select(
        *[pl.col(k) for k in (*spec.key, *extra)],
        pl.col("revision").alias("__old_revision"),
        *[pl.col(v).alias(f"__old_{v}") for v in spec.values],
    )


def _corrected(frame: pl.DataFrame, stamp: datetime) -> pl.DataFrame:
    return frame.with_columns(
        pl.max_horizontal(pl.col("available_at"), pl.lit(stamp, dtype=UTC_DATETIME)).alias("available_at"),
        (pl.col("quality_flags") | _REVISED).cast(pl.Int32).alias("quality_flags"),
    )


def plan_writes(
    incoming: pl.DataFrame,
    existing: pl.DataFrame,
    spec: TableSpec,
    ingested_at: datetime,
    *,
    vintages: bool = False,
) -> tuple[pl.DataFrame, WriteResult]:
    """Decide which incoming rows to insert and with which revision numbers.

    Args:
        incoming: Output of :func:`~mats.data.store.schema.normalize_incoming`.
        existing: Every stored revision of (at least) the incoming keys.
        spec: Table definition.
        ingested_at: When this batch was received.
        vintages: Use vintage mode (see module docstring).

    Returns:
        Rows to insert in stored column order, and the write counts.
    """
    stamp = ensure_utc(ingested_at)
    received = incoming.height
    batch = incoming.with_columns(pl.lit(stamp, dtype=UTC_DATETIME).alias("ingested_at"))
    if vintages:
        return _plan_vintages(batch, existing, spec, stamp, received)
    if existing.is_empty() or received == 0:
        out = batch.with_columns(pl.lit(0, dtype=pl.Int32).alias("revision")).select(spec.stored_columns)
        return out, WriteResult(spec.name, received, out.height, 0)

    joined = batch.join(_old_columns(latest_revisions(existing, spec), spec), on=list(spec.key), how="left")
    is_new = pl.col("__old_revision").is_null()
    new_rows = joined.filter(is_new).with_columns(pl.lit(0, dtype=pl.Int32).alias("revision"))
    revised_rows = _corrected(joined.filter(~is_new & ~_unchanged(spec)), stamp).with_columns(
        (pl.col("__old_revision") + 1).cast(pl.Int32).alias("revision")
    )
    out = pl.concat([new_rows, revised_rows], how="vertical_relaxed").select(spec.stored_columns)
    return out.cast(spec.schema), WriteResult(spec.name, received, new_rows.height, revised_rows.height)  # type: ignore[arg-type]


def _plan_vintages(
    batch: pl.DataFrame, existing: pl.DataFrame, spec: TableSpec, stamp: datetime, received: int
) -> tuple[pl.DataFrame, WriteResult]:
    key = list(spec.key)
    if existing.is_empty():
        joined = batch.with_columns(
            pl.lit(None, dtype=pl.Int32).alias("__old_revision"),
            pl.lit(None, dtype=pl.Int32).alias("__max_revision"),
            *[pl.lit(None).alias(f"__old_{v}") for v in spec.values],
        )
    else:
        per_vintage = existing.sort([*key, "available_at", "revision"]).unique(
            subset=[*key, "available_at"], keep="last", maintain_order=True
        )
        max_revision = existing.group_by(key).agg(pl.col("revision").max().alias("__max_revision"))
        joined = batch.join(
            _old_columns(per_vintage, spec, extra=("available_at",)), on=[*key, "available_at"], how="left"
        ).join(max_revision, on=key, how="left")
    exists = pl.col("__old_revision").is_not_null()
    new_vintages = joined.filter(~exists)
    corrections = _corrected(joined.filter(exists & ~_unchanged(spec)), stamp)
    planned = pl.concat([new_vintages, corrections], how="vertical_relaxed")
    if planned.is_empty():
        return pl.DataFrame(schema=spec.schema), WriteResult(spec.name, received, 0, 0)
    planned = planned.with_columns(
        (
            pl.col("__max_revision").fill_null(-1)
            + pl.col("available_at").rank("ordinal").over(key).cast(pl.Int32)
        )
        .cast(pl.Int32)
        .alias("revision")
    ).with_columns(
        pl.when(pl.col("revision") > 0)
        .then(pl.col("quality_flags") | _REVISED)
        .otherwise(pl.col("quality_flags"))
        .cast(pl.Int32)
        .alias("quality_flags")
    )
    out = planned.select(spec.stored_columns).cast(spec.schema)  # type: ignore[arg-type]
    return out, WriteResult(spec.name, received, new_vintages.height, corrections.height)


def select_as_of(rows: pl.DataFrame, spec: TableSpec, as_of: datetime) -> pl.DataFrame:
    """Return, per key, the row with the greatest ``(available_at, revision)`` at or before ``as_of``."""
    cutoff = ensure_utc(as_of)
    visible = rows.filter(pl.col("available_at") <= pl.lit(cutoff, dtype=UTC_DATETIME))
    if visible.is_empty():
        return visible
    return visible.sort([*spec.key, "available_at", "revision"]).unique(
        subset=list(spec.key), keep="last", maintain_order=True
    )
