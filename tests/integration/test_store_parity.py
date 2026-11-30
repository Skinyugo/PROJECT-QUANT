"""PostgreSQL and in-memory stores must agree on every as-of read for the same write history."""

from __future__ import annotations

import os
import random
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from mats.data.store import MemoryStore, PointInTimeStore

pytestmark = pytest.mark.integration
BASE = datetime(2024, 1, 1, tzinfo=UTC)


@pytest.fixture
def postgres() -> Iterator[PointInTimeStore]:
    from mats.data.store.postgres import PostgresStore

    schema = f"parity_{uuid.uuid4().hex[:10]}"
    store = PostgresStore(os.environ["MATS_TEST_DATABASE_URL"], schema=schema)
    store.migrate()
    try:
        yield store
    finally:
        store._conn.execute(f'DROP SCHEMA "{schema}" CASCADE')
        store.close()


def _observations(rng: random.Random, n: int, *, vintages: bool) -> pl.DataFrame:
    """Random observations; several vintages per key only in vintage mode, as the store requires."""
    rows: dict[tuple[str, int, int], float] = {}
    for _ in range(n):
        series, day, hour = (
            rng.choice(["FRED:A", "FRED:B", "FRED:C"]),
            rng.randint(0, 20),
            rng.randint(0, 2000),
        )
        if not vintages:
            rows = {k: v for k, v in rows.items() if (k[0], k[1]) != (series, day)}
        rows[(series, day, hour)] = rng.uniform(-5, 5)
    return pl.DataFrame(
        {
            "series_id": [k[0] for k in rows],
            "source": ["fred"] * len(rows),
            "event_time": [BASE + timedelta(days=k[1]) for k in rows],
            "available_at": [BASE + timedelta(hours=k[2]) for k in rows],
            "value": list(rows.values()),
        }
    )


def _bars(rng: random.Random, n: int, shift: float) -> pl.DataFrame:
    ends = sorted({BASE + timedelta(days=rng.randint(0, 60), hours=21) for _ in range(n)})
    closes = [100 + shift + rng.uniform(-1, 1) for _ in ends]
    return pl.DataFrame(
        {
            "instrument_id": ["ETF:SPY"] * len(ends),
            "interval": ["1d"] * len(ends),
            "source": ["alpaca"] * len(ends),
            "event_time": ends,
            "available_at": [e + timedelta(minutes=20) for e in ends],
            "open": closes,
            "high": [c + 1 for c in closes],
            "low": [c - 1 for c in closes],
            "close": closes,
        }
    )


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_backends_agree(postgres: PointInTimeStore, seed: int) -> None:
    rng = random.Random(seed)
    memory = MemoryStore()
    for batch in range(4):
        ingested = BASE + timedelta(days=100 + batch)
        vintages = batch % 2 == 0
        obs = _observations(rng, 40, vintages=vintages)
        bars = _bars(rng, 25, shift=batch)
        for store in (memory, postgres):
            store.write_observations(obs, ingested_at=ingested, vintages=vintages)
            store.write_bars(bars, ingested_at=ingested)
    probes = [BASE + timedelta(hours=rng.randint(0, 24 * 110)) for _ in range(25)]
    for as_of in probes:
        a = memory.observations_as_of(as_of, series_ids=["FRED:A", "FRED:B", "FRED:C"])
        b = postgres.observations_as_of(as_of, series_ids=["FRED:A", "FRED:B", "FRED:C"])
        assert a.equals(b), as_of
        c = memory.bars_as_of(as_of, instrument_ids=["ETF:SPY"], interval="1d")
        d = postgres.bars_as_of(as_of, instrument_ids=["ETF:SPY"], interval="1d")
        assert c.equals(d), as_of
