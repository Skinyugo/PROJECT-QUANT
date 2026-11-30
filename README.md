# PROJECT-QUANT · MATS

MATS (multi-asset trading system) is a research, paper-trading, and execution platform for US ETFs, FX, crypto, and oil, built around one rule: **nothing reaches a broker without passing a deterministic risk engine, and the LLM layer never decides or places trades.**

- Design and decisions: [`docs/architecture.md`](docs/architecture.md)
- Data sources, release lags, and revision risk: [`docs/data-dictionary.md`](docs/data-dictionary.md)
- The earlier PPO ETF project and what it taught: [`legacy/`](legacy/README.md)

> Paper trading and research only at this stage. Historical or simulated results are not evidence of future returns. Not investment advice.

## Status

| Module | State |
|---|---|
| 1 · Data layer (point-in-time store, calendars, connectors, quality monitors) | built; awaiting review |
| 2–9 · Macro, microstructure, signals, allocator, risk, backtest/paper, bot, security | not started |

## Quick start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest                 # offline unit, property, and leakage tests
uv run ruff check . && uv run mypy src && uv run lint-imports
```

PostgreSQL integration tests run when `MATS_TEST_DATABASE_URL` points at a disposable database; live API smoke tests run when `MATS_LIVE_TESTS=1`. API keys are read from the environment or a gitignored `.env` (see `.env.example`).

## Ingesting data

```bash
uv run mats data ingest macro --store parquet:var/store            # FRED/ALFRED, EIA, CFTC COT, Cboe, DefiLlama
uv run mats data ingest equities --start 2016-01-01                # Alpaca daily ETF bars + corporate actions
uv run mats data ingest fx --start 2024-01-01T00:00:00+00:00       # OANDA hourly candles
uv run mats data ingest crypto --start 2024-01-01T00:00:00+00:00   # Coinbase hourly candles via CCXT
uv run mats data snapshot --out var/datasets/first --label first   # immutable, content-hashed dataset
```

Use `--store postgres:<url>` (or `MATS_STORE`) for PostgreSQL/TimescaleDB; `uv run mats data migrate` applies the schema.

## Layout

| Path | Contents |
|---|---|
| `src/mats/core` | UTC time discipline, clocks, ids, errors, hash-chained audit log |
| `src/mats/data/calendars` | NYSE, FX 24/5, crypto 24/7, CME energy calendars; 16:30 ET decision schedule; decision-aligned bars |
| `src/mats/data/store` | Point-in-time store (memory/Parquet and PostgreSQL backends), revisions, raw archive, dataset snapshots |
| `src/mats/data/availability.py` | Release-time rules (COT, EIA, macro releases, bar latency) |
| `src/mats/data/reference` | Instrument master, point-in-time universes, as-of corporate-action adjustment |
| `src/mats/data/futures` | CL expiry rule, roll schedules, back-adjusted continuous series |
| `src/mats/data/connectors` | FRED/ALFRED, EIA, CFTC, Cboe, DefiLlama, Alpaca, OANDA, CCXT |
| `src/mats/data/quality` | Stale, gap, outlier, OHLC, non-positive, and cross-source checks |
| `configs/` | Instruments, universes, and source definitions |
| `tests/` | Unit, property-based, leakage, integration (PostgreSQL), and opt-in live tests |
