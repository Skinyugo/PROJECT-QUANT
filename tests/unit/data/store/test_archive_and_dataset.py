from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from mats.core.errors import DataError
from mats.data.store import MemoryStore
from mats.data.store.archive import REDACTED, RawArchive, redact
from mats.data.store.dataset import export_dataset, load_dataset

NOW = datetime(2026, 11, 30, 12, 0, tzinfo=UTC)


def test_archive_roundtrip_is_content_addressed(tmp_path: Path) -> None:
    archive = RawArchive(tmp_path)
    ref = archive.put("fred", {"url": "https://example/fred", "series_id": "DGS10"}, b'{"x": 1}', NOW)
    again = archive.put("fred", {"url": "https://example/fred"}, b'{"x": 1}', NOW)
    assert ref == again
    assert archive.read(ref) == b'{"x": 1}'
    assert ref.path.parent == tmp_path / "fred" / "2026" / "11" / "30"


def test_archive_redacts_secrets_in_sidecar(tmp_path: Path) -> None:
    archive = RawArchive(tmp_path)
    request = {
        "params": {"api_key": "abc123", "series_id": "DGS10"},
        "headers": {"APCA-API-KEY-ID": "id", "APCA-API-SECRET-KEY": "s3cret", "Authorization": "Bearer t"},
    }
    ref = archive.put("alpaca", request, b"{}", NOW)
    text = (ref.path.parent / f"{ref.sha256}.meta.json").read_text()
    for secret in ("abc123", "s3cret", "Bearer t"):
        assert secret not in text
    meta = json.loads(text)
    assert meta["request"]["params"]["series_id"] == "DGS10"
    assert meta["request"]["headers"]["APCA-API-KEY-ID"] == REDACTED


def test_redact_is_recursive() -> None:
    assert redact({"a": {"token": "x", "keep": 1}}) == {"a": {"token": REDACTED, "keep": 1}}


def test_archive_detects_tampering(tmp_path: Path) -> None:
    import gzip

    archive = RawArchive(tmp_path)
    ref = archive.put("cboe", {}, b"DATE,CLOSE\n", NOW)
    ref.path.write_bytes(gzip.compress(b"DATE,CLOSE\n1,2\n"))
    with pytest.raises(ValueError, match="does not match its hash"):
        archive.read(ref)


def _store_with_rows() -> MemoryStore:
    store = MemoryStore()
    end = datetime(2026, 1, 5, 21, tzinfo=UTC)
    store.write_bars(
        pl.DataFrame(
            {
                "instrument_id": ["ETF:SPY"],
                "interval": ["1d"],
                "source": ["alpaca"],
                "event_time": [end],
                "available_at": [end + timedelta(minutes=20)],
                "open": [1.0],
                "high": [2.0],
                "low": [0.5],
                "close": [1.5],
            }
        ),
        ingested_at=NOW,
    )
    return store


def test_dataset_export_load_roundtrip(tmp_path: Path) -> None:
    store = _store_with_rows()
    manifest = export_dataset(store, tmp_path / "ds", label="unit", created_at=NOW)
    loaded, loaded_manifest = load_dataset(tmp_path / "ds")
    assert loaded_manifest.dataset_id == manifest.dataset_id
    assert loaded.all_rows(_bars_spec()).equals(store.all_rows(_bars_spec()))


def test_dataset_id_depends_only_on_contents(tmp_path: Path) -> None:
    a = export_dataset(_store_with_rows(), tmp_path / "a", label="a", created_at=NOW)
    b = export_dataset(_store_with_rows(), tmp_path / "b", label="b", created_at=NOW + timedelta(days=1))
    assert a.dataset_id == b.dataset_id


def test_dataset_is_immutable_and_tamper_evident(tmp_path: Path) -> None:
    export_dataset(_store_with_rows(), tmp_path / "ds", label="unit", created_at=NOW)
    with pytest.raises(DataError, match="immutable"):
        export_dataset(_store_with_rows(), tmp_path / "ds", label="again", created_at=NOW)
    frame = pl.read_parquet(tmp_path / "ds" / "bars.parquet").with_columns(close=pl.lit(9.9))
    frame.write_parquet(tmp_path / "ds" / "bars.parquet")
    with pytest.raises(DataError, match="modified after export"):
        load_dataset(tmp_path / "ds")


def test_memory_store_save_load(tmp_path: Path) -> None:
    store = _store_with_rows()
    store.save(tmp_path / "store")
    assert MemoryStore.load(tmp_path / "store").all_rows(_bars_spec()).equals(store.all_rows(_bars_spec()))


def _bars_spec():  # type: ignore[no-untyped-def]
    from mats.data.store import BARS

    return BARS
