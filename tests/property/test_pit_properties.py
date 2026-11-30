"""Property-based leakage tests for the point-in-time store.

1. ``as_of`` agrees with a brute-force oracle over the stored rows for arbitrary histories.
2. Future perturbation: rows only knowable after ``t`` never change ``as_of(t)``.
3. Corrections ingested after ``t`` never change ``as_of(t)``, whatever they contain.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import polars as pl
from hypothesis import given, settings
from hypothesis import strategies as st

from mats.data.store import OBSERVATIONS, MemoryStore

BASE = datetime(2024, 1, 1, tzinfo=UTC)
SERIES = ["FRED:A", "FRED:B"]

hours = st.integers(min_value=0, max_value=24 * 30)
values = st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False)
row = st.tuples(
    st.sampled_from(SERIES), st.integers(0, 5), hours, values
)  # series, period, avail hour, value


def frame(rows: list[tuple[str, int, int, float]]) -> pl.DataFrame:
    unique: dict[tuple[str, int], tuple[str, int, int, float]] = {}
    for r in rows:
        unique[(r[0], r[1])] = r
    picked = list(unique.values())
    return pl.DataFrame(
        {
            "series_id": [r[0] for r in picked],
            "source": ["fred"] * len(picked),
            "event_time": [BASE + timedelta(days=r[1]) for r in picked],
            "available_at": [BASE + timedelta(hours=r[2]) for r in picked],
            "value": [r[3] for r in picked],
        },
        schema={
            "series_id": pl.String,
            "source": pl.String,
            "event_time": pl.Datetime("us", "UTC"),
            "available_at": pl.Datetime("us", "UTC"),
            "value": pl.Float64,
        },
    )


def oracle(stored: pl.DataFrame, as_of: datetime) -> dict[tuple[str, datetime], float | None]:
    best: dict[tuple[str, datetime], tuple[datetime, int, float | None]] = {}
    for r in stored.iter_rows(named=True):
        if r["available_at"] > as_of:
            continue
        key = (r["series_id"], r["event_time"])
        rank = (r["available_at"], r["revision"])
        if key not in best or rank > best[key][:2]:
            best[key] = (r["available_at"], r["revision"], r["value"])
    return {k: v[2] for k, v in best.items()}


def as_dict(result: pl.DataFrame) -> dict[tuple[str, datetime], float | None]:
    return {(r["series_id"], r["event_time"]): r["value"] for r in result.iter_rows(named=True)}


@settings(max_examples=200, deadline=None)
@given(
    batches=st.lists(st.lists(row, min_size=1, max_size=8), min_size=1, max_size=5),
    probe=hours,
    vintages=st.booleans(),
)
def test_as_of_matches_oracle(
    batches: list[list[tuple[str, int, int, float]]], probe: int, vintages: bool
) -> None:
    store = MemoryStore()
    for i, batch in enumerate(batches):
        ingested = BASE + timedelta(hours=24 * 31 + i)
        store.write_observations(frame(batch), ingested_at=ingested, vintages=vintages)
    as_of = BASE + timedelta(hours=probe)
    expected = oracle(store.all_rows(OBSERVATIONS), as_of)
    assert as_dict(store.observations_as_of(as_of, series_ids=SERIES)) == expected


@settings(max_examples=150, deadline=None)
@given(
    history=st.lists(row, min_size=1, max_size=12), future=st.lists(row, min_size=1, max_size=12), probe=hours
)
def test_future_rows_never_change_the_past(
    history: list[tuple[str, int, int, float]], future: list[tuple[str, int, int, float]], probe: int
) -> None:
    as_of = BASE + timedelta(hours=probe)
    baseline = MemoryStore()
    baseline.write_observations(frame(history), ingested_at=BASE)
    before = as_dict(baseline.observations_as_of(as_of, series_ids=SERIES))
    # Same history plus rows that only become available after `as_of`, written with new periods so they
    # are new keys rather than corrections.
    shifted = [(s, p + 10, probe + 1 + h, v) for s, p, h, v in future]
    perturbed = MemoryStore()
    perturbed.write_observations(frame(history), ingested_at=BASE)
    perturbed.write_observations(frame(shifted), ingested_at=BASE)
    assert as_dict(perturbed.observations_as_of(as_of, series_ids=SERIES)) == before


@settings(max_examples=150, deadline=None)
@given(
    history=st.lists(row, min_size=1, max_size=12),
    new_values=st.lists(values, min_size=12, max_size=12),
    probe=hours,
    delay=st.integers(min_value=1, max_value=1000),
)
def test_late_corrections_never_change_the_past(
    history: list[tuple[str, int, int, float]], new_values: list[float], probe: int, delay: int
) -> None:
    as_of = BASE + timedelta(hours=probe)
    store = MemoryStore()
    store.write_observations(frame(history), ingested_at=BASE)
    before = as_dict(store.observations_as_of(as_of, series_ids=SERIES))
    corrections = [(s, p, h, new_values[i]) for i, (s, p, h, _) in enumerate(history)]
    store.write_observations(frame(corrections), ingested_at=as_of + timedelta(hours=delay))
    assert as_dict(store.observations_as_of(as_of, series_ids=SERIES)) == before
    stored = store.all_rows(OBSERVATIONS)
    revisions = stored.filter(pl.col("revision") > 0)
    assert (revisions["available_at"] >= revisions["ingested_at"]).all()
