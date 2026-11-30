"""Ingestion jobs: run a connector, write its rows to the store, and record the run in the audit log.

Jobs take constructed connectors so they can be tested offline and scheduled later (Prefect flows wrap
these functions in module 7). Every job writes with ``ingested_at = clock.now()``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path

import yaml

from mats.core.audit import AuditLog
from mats.core.clock import Clock
from mats.core.enums import AssetClass
from mats.core.errors import ConfigError
from mats.data.availability import ReleaseRule
from mats.data.connectors.alpaca import AlpacaConnector
from mats.data.connectors.cboe import INDICES, CboeIndexConnector
from mats.data.connectors.ccxt_source import CcxtConnector
from mats.data.connectors.cftc import CftcCotConnector
from mats.data.connectors.defillama import DefiLlamaConnector
from mats.data.connectors.eia import EiaConnector
from mats.data.connectors.fred import FredConnector
from mats.data.connectors.oanda import OandaConnector
from mats.data.reference.instruments import InstrumentMaster
from mats.data.store.base import PointInTimeStore
from mats.data.store.revisions import WriteResult


@dataclass
class IngestContext:
    """Where ingested rows go and how runs are recorded."""

    store: PointInTimeStore
    clock: Clock
    audit: AuditLog | None = None

    def record(self, job: str, results: Sequence[WriteResult], **detail: object) -> None:
        """Append one audit record summarizing a job."""
        if self.audit is not None:
            self.audit.append(
                "data.ingest",
                {
                    "job": job,
                    "received": sum(r.received for r in results),
                    "new": sum(r.new for r in results),
                    "revised": sum(r.revised for r in results),
                    **{k: v for k, v in detail.items() if isinstance(v, str | int | float | bool | list)},
                },
                actor="ingest",
            )


def load_fred_rules(path: Path) -> dict[str, ReleaseRule]:
    """Read ``configs/sources/fred.yaml`` into release rules keyed by FRED series id.

    Raises:
        ConfigError: A malformed entry.
    """
    document = yaml.safe_load(path.read_text()) or {}
    rules: dict[str, ReleaseRule] = {}
    for entry in document.get("series", []):
        try:
            raw_time = entry.get("release_time")
            release = time.fromisoformat(raw_time) if raw_time else None
            rules[str(entry["id"])] = ReleaseRule(
                release, timedelta(minutes=int(entry.get("lag_minutes", 0)))
            )
        except (KeyError, ValueError) as exc:
            raise ConfigError(f"{path}: bad series entry {entry!r} ({exc})") from exc
    return rules


def load_ids(path: Path, section: str) -> list[str]:
    """Return the ``id`` fields of one list section of a source config (or the keys of a mapping)."""
    document = yaml.safe_load(path.read_text()) or {}
    value = document.get(section)
    if isinstance(value, dict):
        return [str(k) for k in value]
    if isinstance(value, list):
        return [str(item["id"]) for item in value]
    raise ConfigError(f"{path}: section {section!r} is missing")


def ingest_fred(
    ctx: IngestContext, connector: FredConnector, rules: Mapping[str, ReleaseRule], start: date | None = None
) -> list[WriteResult]:
    """Ingest every vintage of each configured FRED series (vintage mode)."""
    results = [
        ctx.store.write_observations(
            connector.vintages(series, rule, start), ingested_at=ctx.clock.now(), vintages=True
        )
        for series, rule in rules.items()
    ]
    ctx.record("fred", results, series=list(rules))
    return results


def ingest_eia(
    ctx: IngestContext,
    connector: EiaConnector,
    *,
    weekly_stocks: Sequence[str],
    futures: Sequence[str],
    spot: Sequence[str],
    start: date | None = None,
) -> list[WriteResult]:
    """Ingest EIA inventories, positional WTI settlements, and spot prices."""
    frames = (
        [connector.weekly_stocks(s, start) for s in weekly_stocks]
        + [connector.futures_settlements(s, start) for s in futures]
        + [connector.spot_prices(s, start) for s in spot]
    )
    results = [ctx.store.write_observations(f, ingested_at=ctx.clock.now()) for f in frames]
    ctx.record("eia", results, series=[*weekly_stocks, *futures, *spot])
    return results


def ingest_cot(
    ctx: IngestContext, connector: CftcCotConnector, codes: Sequence[str], start: date | None = None
) -> list[WriteResult]:
    """Ingest COT positions for the configured contract markets."""
    results = [
        ctx.store.write_observations(connector.positions(list(codes), start), ingested_at=ctx.clock.now())
    ]
    ctx.record("cftc_cot", results, codes=list(codes))
    return results


def ingest_cboe(
    ctx: IngestContext, connector: CboeIndexConnector, indices: Sequence[str] = INDICES
) -> list[WriteResult]:
    """Ingest the Cboe volatility index histories."""
    results = [
        ctx.store.write_observations(connector.history(i), ingested_at=ctx.clock.now()) for i in indices
    ]
    ctx.record("cboe", results, indices=list(indices))
    return results


def ingest_defillama(ctx: IngestContext, connector: DefiLlamaConnector) -> list[WriteResult]:
    """Ingest aggregate stablecoin supply."""
    results = [ctx.store.write_observations(connector.stablecoin_supply(), ingested_at=ctx.clock.now())]
    ctx.record("defillama", results)
    return results


def _symbols(master: InstrumentMaster, asset_classes: Sequence[AssetClass], source: str) -> dict[str, str]:
    return {
        instrument.vendor_symbol(source): instrument.id
        for asset_class in asset_classes
        for instrument in master.by_asset_class(asset_class)
        if instrument.primary_source == source
    }


def ingest_alpaca_equities(
    ctx: IngestContext, connector: AlpacaConnector, master: InstrumentMaster, start: date, end: date
) -> list[WriteResult]:
    """Ingest unadjusted daily bars and corporate actions for every Alpaca-sourced ETF/equity."""
    symbols = _symbols(master, [AssetClass.ETF, AssetClass.EQUITY], "alpaca")
    if not symbols:
        raise ConfigError("no ETF or equity instruments use alpaca as primary source")
    bars = connector.stock_daily_bars(symbols, start, end)
    actions = connector.corporate_actions(symbols, start, end)
    results = [
        ctx.store.write_bars(bars, ingested_at=ctx.clock.now()),
        ctx.store.write_corporate_actions(actions, ingested_at=ctx.clock.now()),
    ]
    ctx.record(
        "alpaca_equities", results, symbols=sorted(symbols), start=start.isoformat(), end=end.isoformat()
    )
    return results


def ingest_oanda_hourly(
    ctx: IngestContext, connector: OandaConnector, master: InstrumentMaster, start: datetime, end: datetime
) -> list[WriteResult]:
    """Ingest hourly candles for every OANDA-sourced FX instrument."""
    results = [
        ctx.store.write_bars(
            connector.hourly_candles(vendor, instrument_id, start, end), ingested_at=ctx.clock.now()
        )
        for vendor, instrument_id in _symbols(master, [AssetClass.FX], "oanda").items()
    ]
    ctx.record("oanda_hourly", results, start=start.isoformat(), end=end.isoformat())
    return results


def ingest_ccxt_hourly(
    ctx: IngestContext, connector: CcxtConnector, master: InstrumentMaster, start: datetime, end: datetime
) -> list[WriteResult]:
    """Ingest hourly candles for every crypto instrument whose primary source is this exchange."""
    results = [
        ctx.store.write_bars(
            connector.ohlcv(vendor, instrument_id, "1h", start, end), ingested_at=ctx.clock.now()
        )
        for vendor, instrument_id in _symbols(master, [AssetClass.CRYPTO_SPOT], connector.source).items()
    ]
    ctx.record(f"ccxt_{connector.source}_hourly", results, start=start.isoformat(), end=end.isoformat())
    return results
