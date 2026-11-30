"""``mats`` command line: database migration, ingestion, quality checks, and dataset snapshots.

Stores are named ``parquet:<directory>`` (a local MemoryStore saved as Parquet) or ``postgres:<url>``.
API keys come from the environment or ``.env`` (see ``.env.example``).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Annotated

import typer

from mats.core.audit import AuditLog
from mats.core.clock import SystemClock
from mats.data.connectors import alpaca, cboe, cftc, defillama, eia, fred, oanda
from mats.data.connectors.ccxt_source import CcxtConnector, make_exchange
from mats.data.connectors.http import HttpClient, read_secret
from mats.data.ingest import (
    IngestContext,
    ingest_alpaca_equities,
    ingest_cboe,
    ingest_ccxt_hourly,
    ingest_cot,
    ingest_defillama,
    ingest_eia,
    ingest_fred,
    ingest_oanda_hourly,
    load_fred_rules,
    load_ids,
)
from mats.data.reference.instruments import InstrumentMaster
from mats.data.store.archive import RawArchive
from mats.data.store.base import PointInTimeStore
from mats.data.store.dataset import export_dataset
from mats.data.store.memory import MemoryStore

app = typer.Typer(help="MATS platform tools.", no_args_is_help=True)
data_app = typer.Typer(help="Point-in-time data: ingest, check, snapshot.", no_args_is_help=True)
ingest_app = typer.Typer(help="Pull data from external sources into the store.", no_args_is_help=True)
app.add_typer(data_app, name="data")
data_app.add_typer(ingest_app, name="ingest")

StoreOpt = Annotated[
    str, typer.Option("--store", envvar="MATS_STORE", help="parquet:<dir> or postgres:<url>")
]
ConfigOpt = Annotated[Path, typer.Option("--config-dir", help="Repository configs directory")]
VarOpt = Annotated[Path, typer.Option("--var-dir", envvar="MATS_VAR_DIR", help="Archive and audit directory")]
StartOpt = Annotated[str | None, typer.Option("--start", help="First date (YYYY-MM-DD)")]


@contextmanager
def open_store(spec: str) -> Iterator[PointInTimeStore]:
    """Open a store from its ``parquet:``/``postgres:`` spec; Parquet stores are saved on exit."""
    kind, _, target = spec.partition(":")
    if kind == "parquet":
        directory = Path(target)
        store = MemoryStore.load(directory) if directory.exists() else MemoryStore()
        yield store
        store.save(directory)
    elif kind == "postgres":
        from mats.data.store.postgres import PostgresStore  # noqa: PLC0415 - optional backend

        pg = PostgresStore(target)
        try:
            pg.migrate()
            yield pg
        finally:
            pg.close()
    else:
        raise typer.BadParameter(f"store must be parquet:<dir> or postgres:<url>, got {spec!r}")


@contextmanager
def context(store_spec: str, var_dir: Path) -> Iterator[tuple[IngestContext, RawArchive]]:
    """Open the store, the raw archive, and the audit log for one command."""
    clock = SystemClock()
    with open_store(store_spec) as store, AuditLog(var_dir / "audit" / "ingest.jsonl", clock) as audit:
        yield IngestContext(store, clock, audit), RawArchive(var_dir / "archive")


def _date(value: str | None) -> date | None:
    return date.fromisoformat(value) if value else None


def _report(results: list) -> None:  # type: ignore[type-arg]
    for result in results:
        typer.echo(f"{result.table}: received {result.received}, new {result.new}, revised {result.revised}")


@data_app.command("migrate")
def migrate(database_url: Annotated[str, typer.Option(envvar="MATS_DATABASE_URL")]) -> None:
    """Apply PostgreSQL migrations."""
    from mats.data.store.postgres import PostgresStore  # noqa: PLC0415 - optional backend

    store = PostgresStore(database_url)
    try:
        applied = store.migrate()
    finally:
        store.close()
    typer.echo(f"applied: {applied or 'nothing (schema current)'}")


@ingest_app.command("macro")
def ingest_macro(
    store: StoreOpt = "parquet:var/store",
    config_dir: ConfigOpt = Path("configs"),
    var_dir: VarOpt = Path("var"),
    start: StartOpt = None,
) -> None:
    """FRED/ALFRED, EIA, CFTC COT, Cboe volatility indices, and DefiLlama stablecoin supply."""
    sources = config_dir / "sources"
    with context(store, var_dir) as (ctx, archive):
        fred_client = HttpClient("fred", fred.BASE_URL, archive=archive, min_interval_seconds=0.6)
        rules = load_fred_rules(sources / "fred.yaml")
        _report(
            ingest_fred(
                ctx, fred.FredConnector(fred_client, read_secret("FRED_API_KEY")), rules, _date(start)
            )
        )
        eia_client = HttpClient("eia", eia.BASE_URL, archive=archive, min_interval_seconds=0.5)
        _report(
            ingest_eia(
                ctx,
                eia.EiaConnector(eia_client, read_secret("EIA_API_KEY")),
                weekly_stocks=load_ids(sources / "eia.yaml", "weekly_stocks"),
                futures=load_ids(sources / "eia.yaml", "futures_settlements"),
                spot=load_ids(sources / "eia.yaml", "spot_prices"),
                start=_date(start),
            )
        )
        cot_client = HttpClient("cftc", cftc.BASE_URL, archive=archive)
        codes = load_ids(sources / "cftc.yaml", "markets")
        _report(ingest_cot(ctx, cftc.CftcCotConnector(cot_client), codes, _date(start)))
        _report(ingest_cboe(ctx, cboe.CboeIndexConnector(HttpClient("cboe", cboe.BASE_URL, archive=archive))))
        llama = defillama.DefiLlamaConnector(HttpClient("defillama", defillama.BASE_URL, archive=archive))
        _report(ingest_defillama(ctx, llama))


@ingest_app.command("equities")
def ingest_equities(
    start: Annotated[str, typer.Option(help="First session (YYYY-MM-DD)")],
    end: Annotated[str | None, typer.Option(help="Last session; default yesterday")] = None,
    store: StoreOpt = "parquet:var/store",
    config_dir: ConfigOpt = Path("configs"),
    var_dir: VarOpt = Path("var"),
) -> None:
    """Alpaca daily bars and corporate actions for the configured ETFs."""
    master = InstrumentMaster.from_directory(config_dir / "instruments")
    last = date.fromisoformat(end) if end else datetime.now(UTC).date() - timedelta(days=1)
    with context(store, var_dir) as (ctx, archive):
        headers = alpaca.auth_headers(read_secret("ALPACA_API_KEY_ID"), read_secret("ALPACA_API_SECRET_KEY"))
        client = HttpClient(
            "alpaca", alpaca.DATA_URL, archive=archive, headers=headers, min_interval_seconds=0.35
        )
        connector = alpaca.AlpacaConnector(client)
        _report(ingest_alpaca_equities(ctx, connector, master, date.fromisoformat(start), last))


@ingest_app.command("fx")
def ingest_fx(
    start: Annotated[str, typer.Option(help="First hour, ISO 8601 with offset")],
    end: Annotated[str | None, typer.Option(help="End, ISO 8601 with offset; default now")] = None,
    store: StoreOpt = "parquet:var/store",
    config_dir: ConfigOpt = Path("configs"),
    var_dir: VarOpt = Path("var"),
) -> None:
    """OANDA hourly candles for the configured FX instruments (practice endpoint)."""
    master = InstrumentMaster.from_directory(config_dir / "instruments")
    stop = datetime.fromisoformat(end) if end else datetime.now(UTC)
    with context(store, var_dir) as (ctx, archive):
        headers = oanda.auth_headers(read_secret("OANDA_API_TOKEN"))
        client = HttpClient(
            "oanda", oanda.PRACTICE_URL, archive=archive, headers=headers, min_interval_seconds=0.1
        )
        _report(
            ingest_oanda_hourly(
                ctx, oanda.OandaConnector(client), master, datetime.fromisoformat(start), stop
            )
        )


@ingest_app.command("crypto")
def ingest_crypto(  # noqa: PLR0917 - Typer maps each CLI option to a parameter
    start: Annotated[str, typer.Option(help="First hour, ISO 8601 with offset")],
    exchange: Annotated[str, typer.Option(help="CCXT exchange id, e.g. coinbase or binance")] = "coinbase",
    end: Annotated[str | None, typer.Option(help="End, ISO 8601 with offset; default now")] = None,
    store: StoreOpt = "parquet:var/store",
    config_dir: ConfigOpt = Path("configs"),
    var_dir: VarOpt = Path("var"),
) -> None:
    """Hourly candles for crypto instruments whose primary source is ``exchange``."""
    master = InstrumentMaster.from_directory(config_dir / "instruments")
    stop = datetime.fromisoformat(end) if end else datetime.now(UTC)
    with context(store, var_dir) as (ctx, archive):
        connector = CcxtConnector(make_exchange(exchange), archive=archive, clock=ctx.clock)
        _report(ingest_ccxt_hourly(ctx, connector, master, datetime.fromisoformat(start), stop))


@data_app.command("snapshot")
def snapshot(
    out: Annotated[Path, typer.Option(help="New directory for the dataset")],
    label: Annotated[str, typer.Option(help="Human-readable label")],
    store: StoreOpt = "parquet:var/store",
) -> None:
    """Export an immutable, content-hashed dataset for reproducible research."""
    with open_store(store) as opened:
        manifest = export_dataset(opened, out, label=label, created_at=datetime.now(UTC))
    typer.echo(f"dataset {manifest.dataset_id} written to {out}")


if __name__ == "__main__":  # pragma: no cover
    app()
