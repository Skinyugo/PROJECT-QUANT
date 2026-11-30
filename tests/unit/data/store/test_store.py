"""Behavior of the point-in-time store, identical across backends."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest

from mats.core.errors import DataError
from mats.data.flags import QualityFlag
from mats.data.store import PointInTimeStore


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)  # type: ignore[misc]


T0 = utc(2026, 1, 5, 21, 0)  # Monday close
T1 = utc(2026, 1, 6, 21, 0)  # Tuesday close
LATENCY = timedelta(minutes=20)


def bars(rows: list[tuple[str, datetime, float]], source: str = "alpaca") -> pl.DataFrame:
    return pl.DataFrame(
        {
            "instrument_id": [r[0] for r in rows],
            "interval": ["1d"] * len(rows),
            "source": [source] * len(rows),
            "event_time": [r[1] for r in rows],
            "available_at": [r[1] + LATENCY for r in rows],
            "open": [r[2] for r in rows],
            "high": [r[2] + 1 for r in rows],
            "low": [r[2] - 1 for r in rows],
            "close": [r[2] for r in rows],
            "volume": [1000.0] * len(rows),
        }
    )


def obs(series: str, period: datetime, value: float, available: datetime) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "series_id": [series],
            "source": ["fred"],
            "event_time": [period],
            "available_at": [available],
            "value": [value],
        }
    )


class TestBars:
    def test_visible_only_after_available(self, store: PointInTimeStore) -> None:
        result = store.write_bars(bars([("ETF:SPY", T0, 100.0)]), ingested_at=T1)
        assert (result.new, result.revised, result.unchanged) == (1, 0, 0)
        assert store.bars_as_of(
            T0 + LATENCY - timedelta(microseconds=1), instrument_ids=["ETF:SPY"], interval="1d"
        ).is_empty()
        got = store.bars_as_of(T0 + LATENCY, instrument_ids=["ETF:SPY"], interval="1d")
        assert got["close"].to_list() == [100.0]
        assert got["revision"].to_list() == [0]

    def test_rewrite_is_idempotent(self, store: PointInTimeStore) -> None:
        store.write_bars(bars([("ETF:SPY", T0, 100.0)]), ingested_at=T1)
        again = store.write_bars(bars([("ETF:SPY", T0, 100.0)]), ingested_at=T1 + timedelta(days=1))
        assert (again.new, again.revised, again.unchanged) == (0, 0, 1)
        assert store.all_rows(store_spec("bars")).height == 1

    def test_correction_never_reaches_back_in_time(self, store: PointInTimeStore) -> None:
        store.write_bars(bars([("ETF:SPY", T0, 100.0)]), ingested_at=T1)
        learned = utc(2026, 2, 1, 12, 0)
        result = store.write_bars(bars([("ETF:SPY", T0, 101.0)]), ingested_at=learned)
        assert result.revised == 1
        before = store.bars_as_of(learned - timedelta(seconds=1), instrument_ids=["ETF:SPY"], interval="1d")
        after = store.bars_as_of(learned, instrument_ids=["ETF:SPY"], interval="1d")
        assert before["close"].to_list() == [100.0]
        assert after["close"].to_list() == [101.0]
        assert after["revision"].to_list() == [1]
        assert after["available_at"].to_list() == [learned]
        assert after["quality_flags"][0] & QualityFlag.REVISED

    def test_event_time_range_and_instrument_filter(self, store: PointInTimeStore) -> None:
        store.write_bars(
            bars([("ETF:SPY", T0, 100.0), ("ETF:SPY", T1, 102.0), ("ETF:QQQ", T1, 400.0)]),
            ingested_at=T1 + LATENCY,
        )
        got = store.bars_as_of(T1 + LATENCY, instrument_ids=["ETF:SPY"], interval="1d", start=T1)
        assert got.select("instrument_id", "close").rows() == [("ETF:SPY", 102.0)]

    def test_ambiguous_sources_fail_loudly(self, store: PointInTimeStore) -> None:
        store.write_bars(bars([("CRYPTO:BTC_USD", T0, 1.0)], source="alpaca"), ingested_at=T1)
        store.write_bars(bars([("CRYPTO:BTC_USD", T0, 1.01)], source="binance"), ingested_at=T1)
        with pytest.raises(DataError, match="several sources"):
            store.bars_as_of(T1, instrument_ids=["CRYPTO:BTC_USD"], interval="1d")
        assert store.bars_as_of(T1, instrument_ids=["CRYPTO:BTC_USD"], interval="1d", source="binance")[
            "close"
        ].to_list() == [1.01]

    def test_rejects_bars_available_before_they_end(self, store: PointInTimeStore) -> None:
        bad = bars([("ETF:SPY", T0, 100.0)]).with_columns(
            available_at=pl.col("event_time") - timedelta(minutes=1)
        )
        with pytest.raises(DataError, match="available before they end"):
            store.write_bars(bad, ingested_at=T1)

    def test_rejects_duplicates_nulls_and_naive_times(self, store: PointInTimeStore) -> None:
        with pytest.raises(DataError, match="duplicate keys"):
            store.write_bars(bars([("ETF:SPY", T0, 1.0), ("ETF:SPY", T0, 2.0)]), ingested_at=T1)
        with pytest.raises(DataError, match="null values"):
            store.write_bars(
                bars([("ETF:SPY", T0, 1.0)]).with_columns(close=pl.lit(None, pl.Float64)), ingested_at=T1
            )
        naive = bars([("ETF:SPY", T0, 1.0)]).with_columns(pl.col("event_time").dt.replace_time_zone(None))
        with pytest.raises(DataError, match="timezone-aware"):
            store.write_bars(naive, ingested_at=T1)

    def test_nan_becomes_null(self, store: PointInTimeStore) -> None:
        store.write_bars(
            bars([("ETF:SPY", T0, 100.0)]).with_columns(vwap=pl.lit(float("nan"))), ingested_at=T1
        )
        assert store.bars_as_of(T1, instrument_ids=["ETF:SPY"], interval="1d")["vwap"].to_list() == [None]


class TestObservations:
    PERIOD = utc(2026, 1, 1)
    FIRST = utc(2026, 2, 6, 14, 30)  # first release of January payrolls
    SECOND = utc(2026, 3, 6, 14, 30)  # revised in the next release
    INGESTED = utc(2026, 11, 30)  # backfilled long afterwards

    def test_vintages_keep_their_publication_time(self, store: PointInTimeStore) -> None:
        both = pl.concat(
            [
                obs("FRED:PAYEMS", self.PERIOD, 150.0, self.FIRST),
                obs("FRED:PAYEMS", self.PERIOD, 135.0, self.SECOND),
            ]
        )
        result = store.write_observations(both, ingested_at=self.INGESTED, vintages=True)
        assert (result.new, result.revised) == (2, 0)
        between = store.observations_as_of(self.SECOND - timedelta(seconds=1), series_ids=["FRED:PAYEMS"])
        assert between["value"].to_list() == [150.0]
        later = store.observations_as_of(self.SECOND, series_ids=["FRED:PAYEMS"])
        assert later.select("value", "revision").rows() == [(135.0, 1)]

    def test_vintages_written_in_separate_batches_and_reingested(self, store: PointInTimeStore) -> None:
        store.write_observations(
            obs("FRED:PAYEMS", self.PERIOD, 135.0, self.SECOND), ingested_at=self.INGESTED, vintages=True
        )
        store.write_observations(
            obs("FRED:PAYEMS", self.PERIOD, 150.0, self.FIRST), ingested_at=self.INGESTED, vintages=True
        )
        again = store.write_observations(
            obs("FRED:PAYEMS", self.PERIOD, 150.0, self.FIRST), ingested_at=self.INGESTED, vintages=True
        )
        assert again.unchanged == 1
        assert store.observations_as_of(self.FIRST, series_ids=["FRED:PAYEMS"])["value"].to_list() == [150.0]
        assert store.observations_as_of(self.SECOND, series_ids=["FRED:PAYEMS"])["value"].to_list() == [135.0]

    def test_a_corrected_vintage_is_only_visible_once_received(self, store: PointInTimeStore) -> None:
        store.write_observations(
            obs("FRED:PAYEMS", self.PERIOD, 150.0, self.FIRST), ingested_at=self.INGESTED, vintages=True
        )
        learned = utc(2026, 12, 1)
        result = store.write_observations(
            obs("FRED:PAYEMS", self.PERIOD, 151.0, self.FIRST), ingested_at=learned, vintages=True
        )
        assert result.revised == 1
        assert store.observations_as_of(self.SECOND, series_ids=["FRED:PAYEMS"])["value"].to_list() == [150.0]
        assert store.observations_as_of(learned, series_ids=["FRED:PAYEMS"])["value"].to_list() == [151.0]

    def test_without_vintages_a_changed_value_is_a_late_correction(self, store: PointInTimeStore) -> None:
        store.write_observations(
            obs("DEFILLAMA:STABLES", self.PERIOD, 150.0, self.FIRST), ingested_at=self.FIRST
        )
        # The source now reports a different value and claims the old availability; we cannot trust that.
        store.write_observations(
            obs("DEFILLAMA:STABLES", self.PERIOD, 135.0, self.FIRST), ingested_at=self.INGESTED
        )
        assert store.observations_as_of(self.SECOND, series_ids=["DEFILLAMA:STABLES"])["value"].to_list() == [
            150.0
        ]
        assert store.observations_as_of(self.INGESTED, series_ids=["DEFILLAMA:STABLES"])[
            "value"
        ].to_list() == [135.0]

    def test_vintage_mode_still_rejects_exact_duplicates(self, store: PointInTimeStore) -> None:
        dup = pl.concat(
            [obs("FRED:X", self.PERIOD, 1.0, self.FIRST), obs("FRED:X", self.PERIOD, 2.0, self.FIRST)]
        )
        with pytest.raises(DataError, match="duplicate keys"):
            store.write_observations(dup, ingested_at=self.INGESTED, vintages=True)

    def test_scheduled_events_may_be_known_before_they_happen(self, store: PointInTimeStore) -> None:
        meeting = utc(2026, 12, 16, 19, 0)
        store.write_observations(obs("CAL:FOMC", meeting, 1.0, utc(2025, 12, 1)), ingested_at=utc(2026, 1, 1))
        assert store.observations_as_of(utc(2026, 6, 1), series_ids=["CAL:FOMC"]).height == 1


class TestCorporateActions:
    def test_announced_future_split_is_visible(self, store: PointInTimeStore) -> None:
        frame = pl.DataFrame(
            {
                "instrument_id": ["ETF:XYZ"],
                "action_type": ["split"],
                "ex_date": [date(2026, 3, 2)],
                "source": ["alpaca"],
                "available_at": [utc(2026, 2, 1, 13, 0)],
                "split_ratio": [4.0],
            }
        )
        store.write_corporate_actions(frame, ingested_at=utc(2026, 11, 30))
        assert store.corporate_actions_as_of(utc(2026, 1, 31), instrument_ids=["ETF:XYZ"]).is_empty()
        seen = store.corporate_actions_as_of(utc(2026, 2, 2), instrument_ids=["ETF:XYZ"])
        assert seen["split_ratio"].to_list() == [4.0]

    def test_unknown_action_type_rejected(self, store: PointInTimeStore) -> None:
        frame = pl.DataFrame(
            {
                "instrument_id": ["ETF:XYZ"],
                "action_type": ["merger"],
                "ex_date": [date(2026, 3, 2)],
                "source": ["alpaca"],
                "available_at": [utc(2026, 2, 1)],
            }
        )
        with pytest.raises(DataError, match="unknown action types"):
            store.write_corporate_actions(frame, ingested_at=utc(2026, 11, 30))


def store_spec(name: str):  # type: ignore[no-untyped-def]
    from mats.data.store import ALL_TABLES

    return next(s for s in ALL_TABLES if s.name == name)
