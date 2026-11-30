"""Immutable, content-hashed dataset snapshots for reproducible research.

An experiment records the ``dataset_id`` it ran on. The id is a hash of the table contents (rows sorted by
key and revision, serialized as CSV), so identical data always yields the same id regardless of Parquet
encoder versions, and :func:`load_dataset` refuses files whose contents no longer match the manifest.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import polars as pl

import mats
from mats.core.errors import DataError
from mats.core.time import ensure_utc
from mats.data.store.base import ALL_TABLES, PointInTimeStore
from mats.data.store.memory import MemoryStore
from mats.data.store.schema import TableSpec


@dataclass(frozen=True)
class DatasetManifest:
    """Identity and contents of one exported dataset."""

    dataset_id: str
    label: str
    created_at: datetime
    tables: dict[str, dict[str, str | int]]


def _content_hash(frame: pl.DataFrame, spec: TableSpec) -> str:
    canonical = frame.sort([*spec.key, "revision"]).select(spec.stored_columns)
    return hashlib.sha256(canonical.write_csv().encode("utf-8")).hexdigest()


def export_dataset(
    store: PointInTimeStore, directory: Path, *, label: str, created_at: datetime
) -> DatasetManifest:
    """Write every table (all revisions) and a manifest to a new directory.

    Raises:
        DataError: ``directory`` already contains a manifest (snapshots are never overwritten).
    """
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        raise DataError(f"{directory} already holds a dataset; snapshots are immutable")
    directory.mkdir(parents=True, exist_ok=True)
    tables: dict[str, dict[str, str | int]] = {}
    for spec in ALL_TABLES:
        frame = store.all_rows(spec)
        frame.write_parquet(directory / f"{spec.name}.parquet")
        tables[spec.name] = {"rows": frame.height, "sha256": _content_hash(frame, spec)}
    dataset_id = hashlib.sha256(
        json.dumps({name: t["sha256"] for name, t in sorted(tables.items())}).encode()
    ).hexdigest()
    manifest = DatasetManifest(dataset_id, label, ensure_utc(created_at), tables)
    manifest_path.write_text(
        json.dumps(
            {
                "dataset_id": manifest.dataset_id,
                "label": manifest.label,
                "created_at": manifest.created_at.isoformat(),
                "mats_version": mats.__version__,
                "tables": manifest.tables,
            },
            indent=2,
        )
    )
    return manifest


def load_dataset(directory: Path) -> tuple[MemoryStore, DatasetManifest]:
    """Load a dataset written by :func:`export_dataset`, verifying every table hash.

    Raises:
        DataError: Missing manifest, or table contents that differ from the manifest.
    """
    manifest_path = directory / "manifest.json"
    if not manifest_path.exists():
        raise DataError(f"{directory} has no manifest.json")
    raw = json.loads(manifest_path.read_text())
    store = MemoryStore.load(directory)
    for spec in ALL_TABLES:
        expected = raw["tables"][spec.name]["sha256"]
        actual = _content_hash(store.all_rows(spec), spec)
        if actual != expected:
            raise DataError(f"dataset {raw['dataset_id']}: table {spec.name} was modified after export")
    manifest = DatasetManifest(
        raw["dataset_id"], raw["label"], datetime.fromisoformat(raw["created_at"]), raw["tables"]
    )
    return store, manifest
