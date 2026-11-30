"""Run store tests against every backend: memory always, PostgreSQL when a test database is configured."""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator

import pytest

from mats.data.store import MemoryStore, PointInTimeStore


@pytest.fixture(params=["memory", pytest.param("postgres", marks=pytest.mark.integration)])
def store(request: pytest.FixtureRequest) -> Iterator[PointInTimeStore]:
    """A fresh, empty store per test; PostgreSQL tests use a throwaway schema."""
    if request.param == "memory":
        yield MemoryStore()
        return
    from mats.data.store.postgres import PostgresStore

    schema = f"test_{uuid.uuid4().hex[:12]}"
    pg = PostgresStore(os.environ["MATS_TEST_DATABASE_URL"], schema=schema)
    pg.migrate()
    try:
        yield pg
    finally:
        pg._conn.execute(f'DROP SCHEMA "{schema}" CASCADE')
        pg.close()
