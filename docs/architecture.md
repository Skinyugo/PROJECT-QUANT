# MATS: multi-asset AI trading platform — architecture proposal

> **Status:** v0.2, design approved 2026-11-30. Module 1 (data layer) is in progress. "MATS" (multi-asset trading system) is a working name.
>
> **Not legal advice.** Section 12 flags where licensing is likely needed. Confirm every item with counsel before offering anything to other people.

## 0. Decisions and prior evidence

Decisions recorded on 2026-11-30:

| Question | Decision | Consequence |
|---|---|---|
| Trading horizon | 1–10 day swing | One daily decision cycle (16:30 ET); daily and hourly bars; microstructure serves execution and costs, not intraday alpha |
| Jurisdiction | Kenya, for the operator and the first retail market | §12 is Kenya-first; user-facing times in Africa/Nairobi (EAT, UTC+3, no daylight saving) |
| Data | Free sources first | ETF/FX/crypto/oil universe; no single stocks until survivorship-free data is bought; oil curve from EIA's positional futures series |
| Repository | `Skinyugo/PROJECT-QUANT` | The earlier project moved unchanged to `legacy/etf-ppo-v1/` |
| Module order after module 1 | Pending confirmation | Recommendation in §13 |

Prior evidence from `legacy/etf-ppo-v1/` (the earlier PPO ETF trader, 358 held-out weeks): its RL policy reached a Sharpe ratio of 0.29 against 0.65 for buy-and-hold SPY and 0.54 for equal weight, and removing its risk agent raised Sharpe to 0.48 because the drawdown brake and volatility cap kept it under-invested through the 2020 and 2022 recoveries. Two design consequences follow: the RL allocator must beat simple benchmarks before it ships (§6), and every backtest reports the cost of each risk control while drawdown halts carry explicit re-entry rules (§7).

## 1. Non-negotiables

1. **Decision path:** data → macro and microstructure analytics → ML signals → allocator → **risk engine (hard veto)** → execution. No order reaches a broker without an `ApprovedOrder` minted by the risk engine.
2. **The LLM is outside the decision path.** Grok explains, summarizes, answers questions, and turns requests into structured commands. The bot service holds no broker credentials and has no order tool. Trade confirmations are deterministic UI actions bound to a hashed trade intent, never LLM text.
3. **Point-in-time everything.** Every stored fact records when it became knowable (`available_at`). Research, backtests, and live code read data only through `as_of(t)`.
4. **One engine** for backtest, paper, and live. Only the clock, the data feed, and the broker adapter change between modes.
5. **The risk engine is deterministic code:** pure functions, `Decimal` arithmetic, no ML or LLM imports (enforced in CI), and every decision logged with a hash of its complete inputs.
6. **Risky features are off by default** and switchable per jurisdiction: personalized advice, auto-trading, CFDs, perps, leverage.
7. **A Sharpe ratio above 2.5 on daily data is a bug until proven otherwise.** The run is flagged and cannot be promoted.

## 2. Architecture

```
 Vendors · brokers · FRED/ALFRED · EIA · CFTC · CBOE · news · crypto flows
                               │
 ┌─────────────────────────────▼──────────────────────────────┐
 │ 1 DATA (point-in-time)                                     │
 │   connectors → immutable raw archive → quality monitors    │
 │   → TimescaleDB (event_time, available_at, revision)       │
 │   → as_of(t) read API                                      │
 │   calendars · corporate actions · PIT universes · rolls    │
 └───────┬───────────────────┬───────────────────────┬────────┘
         ▼                   ▼                       ▼
  2 MACRO              3 MICROSTRUCTURE        4 FEATURE REGISTRY
  regime · 0–100       liquidity score ·       every feature declares
  risk appetite ·      impact model ·          its sources and lag
  event calendar       execution windows             │
         └──────────┬────────┴───────────────────────┘
                    ▼
  4 ML SIGNALS   p(up) · E[r] · confidence · SHAP drivers
                    ▼
  5 ALLOCATOR    RL policy, or the best benchmark if RL loses
                    ▼  target weights
 ╔═════════════════════════════════════════════════════════════╗
 ║ 6 RISK ENGINE   deterministic · Decimal · HARD VETO          ║
 ║ per-trade · portfolio · drawdown · events · ops · kill switch║
 ╚════════════════════╤════════════════════════════════════════╝
                      ▼  ApprovedOrder (signed) only
  EXECUTION   OMS · idempotent client order ids · broker-side stops
              sim broker │ paper/practice/testnet │ live (gated)
                      ▼
  fills → accounting → reconciliation → audit log (hash-chained)

  8 BOT  (separate service · no broker keys · no order tool)
  Telegram / web → guardrails → LLM interface (xAI Grok)
    → whitelisted tools → Platform API (scoped token)
    propose_trade → TradeIntent → risk preview → card shown to user
    → user taps signed Confirm → risk re-check → execution
```

```mermaid
flowchart TB
  EXT[Vendors, brokers, FRED/ALFRED, EIA, CFTC, CBOE, news, crypto flows] --> C
  subgraph DATA[1 Data layer - point-in-time]
    C[Connectors] --> RAW[(Raw archive, immutable)]
    RAW --> Q[Normalizers + quality monitors]
    Q --> PIT[(TimescaleDB: event_time, available_at, revision)]
    REF[Calendars, corporate actions, PIT universes, futures chains and rolls] --> PIT
    PIT --> ASOF[[as_of t API]]
  end
  ASOF --> MACRO[2 Macro: regime, risk appetite 0-100, events]
  ASOF --> MICRO[3 Microstructure: liquidity, impact, execution windows]
  ASOF --> FEAT[4 Feature registry with documented lags]
  MACRO --> FEAT
  MICRO --> FEAT
  FEAT --> SIG[4 ML signals: p_up, E r, confidence, SHAP]
  SIG --> ALLOC[5 Allocator: RL or best benchmark]
  ALLOC --> RISK{{6 Risk engine: deterministic, HARD VETO}}
  MACRO -. event calendar .-> RISK
  MICRO -. liquidity, stale data .-> RISK
  RISK -->|ApprovedOrder only| OMS[Execution: OMS, broker-side stops, reconciliation]
  OMS --> SIM[Sim broker]
  OMS --> PAPER[Paper / practice / testnet]
  OMS --> LIVE[Live, gated]
  SIM --> FILLS[Fills and accounting]
  PAPER --> FILLS
  LIVE --> FILLS
  FILLS --> RISK
  FILLS --> AUD[(Audit log, hash-chained)]
  subgraph BOT[8 Conversational layer - outside the decision path]
    CH[Telegram / web] --> GR[Guardrails]
    GR --> LLM[LLM interface: xAI Grok]
    LLM -->|whitelisted tools| API[Platform API, scoped token]
  end
  API -->|propose_trade creates TradeIntent| RISK
  API -->|pause_trading| RISK
  CH -->|signed confirm tap, not LLM text| CONF[Confirmation service]
  CONF --> RISK
```

There is deliberately no edge from the conversational layer to the execution layer.

### 2.1 Trade lifecycle (mode b: the user confirms every trade)

1. A scheduled flow computes signals and target weights. These are shared across users.
2. The proposal generator maps the targets onto each opted-in account, using its equity, risk profile, and the instruments allowed in the user's jurisdiction, and produces `TradeIntent`s.
3. Risk engine **preview:** sized quantity, stop, risk in money and percent, and the reasons for any resize or veto.
4. The user sees a card rendered by templates from the intent (the LLM does not produce the numbers) with Confirm and Reject buttons. The confirm token is single-use, expires (default 5 minutes), and is bound to the intent hash and a price band.
5. On confirm, the risk engine runs a **binding re-check** on a fresh snapshot and mints an `ApprovedOrder` (HMAC-signed). The OMS verifies the signature and sends the order with a broker-side stop (bracket or OCO).
6. Fills → accounting → reconciliation → audit log → user notification.

User-initiated requests in chat ("buy 0.05 BTC") take the same path through `propose_trade`. The system may resize or reject the request, and the LLM explains why.

### 2.2 Processes (one codebase, several containers)

| Service | Role | Holds broker credentials? |
|---|---|---|
| `ingest` (Prefect workers) | connectors → raw archive → PIT store; quality monitors | data-vendor keys only |
| `analytics` (Prefect flows) | macro, microstructure, features, signals, allocation targets | no |
| `trading-core` | engine, risk, OMS, reconciliation; one writer per account | yes, decrypted in memory only |
| `api` (FastAPI) | users, accounts, proposals, confirmations, dashboard data | no |
| `bot` | channels, guardrails, LLM, tool calls into `api` | no |
| `dashboard` (Streamlit) | read-only paper-trading views | no |
| infrastructure | TimescaleDB, Redis, Prefect server, MLflow, Prometheus/Grafana/Alertmanager, Vault or cloud KMS | — |

PostgreSQL is the source of truth. Redis carries event fan-out and kill-switch flags; the flags are also persisted in PostgreSQL, so losing Redis fails closed. Order intents move from `api` to `trading-core` through a transactional outbox.

## 3. Repository layout

```
mats/
├── README.md
├── pyproject.toml              # one distribution "mats"; uv; ruff, mypy, pytest config
├── uv.lock
├── .importlinter               # architecture contracts (§3.1)
├── .github/workflows/ci.yml    # lint, type-check, tests, import contracts, coverage gates
├── docker/
│   ├── compose.yml             # timescaledb, redis, prefect, mlflow, prometheus, grafana
│   └── Dockerfile
├── configs/
│   ├── instruments/            # instrument master seeds: tick, lot, multiplier, calendar
│   ├── universes/              # point-in-time universe definitions
│   ├── risk/                   # platform caps, jurisdiction caps, profiles (schema-validated)
│   ├── jurisdictions/          # per-region feature flags
│   └── strategies/             # strategy and experiment configs
├── legacy/etf-ppo-v1/          # earlier PPO ETF project, unchanged
├── var/                        # local data: raw archive, Parquet store, snapshots (gitignored)
├── src/mats/
│   ├── core/                   # domain types, Decimal money/qty, clock, ids, events, audit API
│   ├── data/
│   │   ├── calendars/          # session calendars, decision-time snapshots, DST handling
│   │   ├── connectors/         # alpaca, oanda, ibkr, ccxt, fred_alfred, eia, cftc_cot, cboe, news
│   │   ├── store/              # bitemporal PIT store, as_of(), SQL migrations, Parquet snapshots
│   │   ├── reference/          # instrument master, corporate actions, universes
│   │   ├── futures/            # contract chains, roll rules, back-adjusted continuous series
│   │   └── quality/            # stale, gap, outlier, OHLC-consistency monitors
│   ├── macro/                  # rates, inflation, labor, USD, credit, vol, oil, FX, crypto; regime; report
│   ├── micro/                  # spreads, depth, flow imbalance, VWAP deviation, RV, VPIN, impact model
│   ├── signals/
│   │   ├── features/           # feature registry: each feature declares sources and lag
│   │   ├── labeling/           # triple barrier, meta-labels, uniqueness weights
│   │   ├── models/             # linear, LightGBM, sequence models (gated)
│   │   ├── validation/         # purged k-fold + embargo, CPCV, walk-forward, DSR, PBO, holdout vault
│   │   └── explain/            # SHAP → plain-language drivers (templated)
│   ├── allocator/
│   │   ├── env/                # Gymnasium environment
│   │   ├── sim/                # costs, slippage, funding, borrow, latency, partial fills
│   │   ├── benchmarks/         # equal weight, inverse vol, ERC, HRP, mean-variance, signal-weighted
│   │   └── rl/                 # PPO/SAC training, seeds, robustness reports
│   ├── risk/                   # deterministic engine: rules/, limits, state machine, decision log
│   ├── execution/              # OMS, order state machine, broker adapters, reconciliation, kill switch
│   ├── engine/                 # event loop shared by backtest | paper | live
│   ├── reporting/              # tear sheets, stress tests, attribution, paper vs backtest
│   ├── api/                    # FastAPI: auth, users, accounts, proposals, confirmations, admin
│   ├── bot/
│   │   ├── llm/                # provider-agnostic interface; xAI adapter
│   │   ├── tools/              # whitelisted tool schemas → Platform API client
│   │   ├── guardrails/         # input/output policies, behavior monitors
│   │   ├── render/             # recommendation cards: numbers from data, not from the LLM
│   │   └── channels/           # telegram, web (whatsapp, discord later)
│   ├── compliance/             # jurisdiction flags, disclosures, KYC/AML hooks, retention
│   ├── security/               # envelope encryption, 2FA, rate limits
│   └── ops/                    # metrics, drift and divergence monitors, auto de-risk hooks
├── flows/                      # Prefect flows: ingest, quality, features, retrain, reports
├── dashboards/                 # Streamlit paper-trading dashboard; Grafana JSON
├── research/                   # notebooks: read via as_of() only, no holdout access
├── reports/                    # per-strategy research reports, including failure modes
├── tests/
│   ├── unit/
│   ├── property/               # Hypothesis: risk-engine invariants, limit monotonicity
│   ├── leakage/                # future perturbation, availability lags, purge/embargo, holdout
│   ├── integration/            # Timescale (testcontainers), broker sandboxes (opt-in)
│   └── parity/                 # vectorized vs event-driven; backtest vs paper replay
└── docs/
    ├── architecture.md         # this document
    ├── adr/                    # one record per decision
    ├── data-dictionary.md      # every series and feature with its source and availability lag
    ├── risk-limits.md
    └── launch-checklist.md     # "safe for me" vs "safe for retail users"
```

### 3.1 Boundaries enforced in CI (import-linter)

- `mats.risk` imports only `mats.core`, the standard library, and NumPy. ML, RL, and LLM packages, broker SDKs, and every other `mats` package are forbidden. Event calendars, liquidity data, and data-quality flags reach the risk engine as values in its input snapshot.
- `mats.bot` must not import `mats.execution`, `mats.engine`, `mats.risk`, `mats.security`, or any broker SDK. It reaches the platform only through `mats.api.client`.
- `mats.execution` accepts only `ApprovedOrder` objects. Only `mats.risk` can construct them, and each carries an HMAC that the OMS verifies at submit time.
- Layering: `core` ← `data` ← `macro`/`micro` ← `signals` ← `allocator` ← `engine`.
- Research notebooks cannot import the holdout vault.

## 4. Data layer (module 1)

### 4.1 Point-in-time (bitemporal) model

Every fact row carries:

- `event_time`: the period the fact describes (bar end, reference period, report date)
- `available_at`: the earliest time the fact was knowable to us (publication time plus documented latency)
- `ingested_at`: when we stored it
- `revision`: the vintage number for revised series
- `source` and `quality_flags`

`as_of(t)` returns the rows with `available_at <= t`, taking the latest revision known at `t`. Raw vendor payloads are archived immutably so any normalization can be replayed. Every experiment references an immutable, content-hashed Parquet snapshot exported from the store.

**`available_at` means when our live pipeline would have had the value**, not when the market first knew it. It is derived from the source we will actually use live, its update schedule, and our polling schedule. Where that time is uncertain, the default is conservative (later), because a late timestamp only withholds information while an early one leaks it. Paper trading logs the actual arrival time of every value so these defaults can be tightened with evidence.

A correction to an already-stored value becomes a new revision whose `available_at` is the time we learned of it, so backfilled corrections never reach back into the past. Sources without vintage history (for example DefiLlama, EIA weekly data, CBOE CSVs) are marked "revision risk" in the data dictionary.

Availability rules (examples; `docs/data-dictionary.md` will document every series):

| Data | `event_time` | `available_at` |
|---|---|---|
| CFTC Commitments of Traders | Tuesday positions | Friday 15:30 ET release (holiday-shifted) |
| EIA Weekly Petroleum Status Report | week ending Friday | Wednesday 10:30 ET (holiday-shifted) |
| CPI, payrolls, PMIs | reference month | scheduled release time; first-release value, later vintages stored as revisions |
| FRED series | observation date | ALFRED vintage date (real-time period) |
| Daily bar | bar end | bar end plus vendor latency |
| Corporate action | ex-date | announcement time when known, otherwise a conservative fallback |
| Index or universe membership | effective date | announcement time |
| News item | — | vendor first-seen timestamp, not the article's (often edited) published field |

### 4.2 Time zones and session calendars

- Storage is UTC (`timestamptz`). Conversion to local time happens at the edges with IANA zones.
- Calendars: US equities (NYSE/Nasdaq holidays and half days), CME Globex energy (CL, MCL, BZ), FX 24/5 (Sunday 17:00 to Friday 17:00 America/New_York), crypto 24/7.
- Daily bar conventions: equities 16:00 ET close; FX 17:00 New York; crypto 00:00 UTC; futures at exchange settlement.
- **Cross-asset decisions use one snapshot time** (proposal: 16:30 ET for the daily cycle) and take the last price available at that moment for every asset. Mixing each market's own "daily close" leaks: the crypto 00:00 UTC close comes 3–4 hours after the US equity close, depending on daylight saving time.
- Execution windows differ by asset class: equities trade from the next open; FX avoids the 17:00 ET rollover, when spreads widen; the backtester models each window explicitly.
- For 24-hour markets (FX, crypto) the store keeps hourly bars, and daily bars are built from them so that each one closes exactly at a decision time.
- User-facing times are shown in Africa/Nairobi (EAT, UTC+3). The 16:30 ET decision falls at 00:30 EAT during US standard time and 23:30 EAT during US daylight time, so daily reports go out at 07:00 EAT.
- Tests cover US and EU daylight-saving transitions (they differ by up to three weeks), holidays, half days, and weekend gaps.

### 4.3 Prices, corporate actions, and universes

- Store unadjusted prices plus corporate-action events, and compute adjusted series as of `t`. Return features use adjusted prices. **Price-level features and filters (for example "price < $5") use unadjusted as-of prices**, because back-adjusted levels embed future splits and dividends.
- Universes are point-in-time membership tables that include delisted instruments. Free equity data is survivorship-biased, so until a survivorship-free source is purchased, research uses a fixed ETF, FX, crypto, and oil universe in which each instrument enters at its inception date (§15, Q3).

### 4.4 Futures (oil)

- Store individual contracts (expiry, last trade date) and build continuous series from them.
- Roll rule (proposal): roll N business days before the broker's forced-liquidation date for physically delivered CL/MCL, or on an open-interest crossover, decided with data available at the prior close. Every roll is logged in `roll_schedule` with its `decided_at`.
- Ratio back-adjustment for return series, because difference adjustment can produce negative prices. Keep the raw front-month series for level features, and handle genuinely negative prices (the May 2020 WTI contract settled at −$37.63 on 20 April 2020).
- For small accounts: one CL contract is 1,000 barrels, and Micro WTI (MCL, 100 barrels) makes futures sizing feasible. ETFs such as USO and BNO are not spot oil; they carry roll costs in contango.
- Free-data edition: individual-contract history is not free, so the curve comes from EIA's positional NYMEX series (contracts 1–4, daily settlements), with roll dates from the CL expiry rule and conservative weekly availability (EIA publishes these prices on a weekly schedule). Tradable oil exposure starts with USO and BNO, whose prices arrive with the equity data.

### 4.5 Data-quality monitors

Calendar-aware stale-price detection (no update for k expected intervals during a session), missing bars relative to the calendar, robust outliers (MAD z-score of returns, cross-venue comparison), OHLC consistency, zero or negative prices where invalid, duplicate or non-monotonic timestamps, and volume anomalies. Results are stored as `quality_flags` and passed into the risk engine snapshot; stale data halts trading in that instrument.

## 5. Analytics and signals (modules 2–4): key decisions

- **Regime model:** HMM or clustering fit on an expanding window. Labels at `t` come from **filtered** probabilities only, because smoothed probabilities and Viterbi paths use future data. States are re-ordered after each refit (by mean and volatility) to prevent label switching. Expect the regime label to be mostly coincident: useful for risk scaling, less so for predicting returns.
- **Macro inputs that need paid or licensed data:** consensus forecasts (needed for "surprises"), the implied policy path (fed funds futures or OIS), DXY itself (FRED's broad trade-weighted dollar index is a free proxy, not DXY), and ISM/S&P Global PMIs.
- **Microstructure:** at a daily horizon, order-flow imbalance and VPIN carry little alpha. Their information decays within seconds to minutes, and VPIN's predictive power is disputed in the literature. Their main uses are execution timing, the liquidity score, and the cost model (square-root impact calibrated per asset). Daily-computable proxies feed the model: Amihud illiquidity, the Corwin–Schultz spread estimator, realized volatility from 5-minute bars, and overnight versus intraday returns. Dealer-gamma estimates need options data with open interest plus an assumption about dealer positioning, so they are treated as noisy.
- **Labels:** triple barrier with volatility-scaled barriers, sample weights by label uniqueness, and meta-labeling for bet sizing.
- **Validation:** purged K-fold with an embargo at least as long as the label horizon; combinatorial purged CV for a distribution of out-of-sample paths; walk-forward retraining; all preprocessing fit inside the training folds; nested search for hyperparameters; a holdout vault (one logged unlock, after which the holdout is burned); deflated Sharpe ratio and probability of backtest overfitting computed from **all** logged trials, including failures.
- **LLM and FinBERT sentiment:** an LLM scoring old news already knows what happened next. LLM-derived features are therefore evaluated only on data after that model's training cutoff. Historical backtests use older encoder models (FinBERT-class), which carry the same caveat to a smaller degree.
- **Model ladder:** linear and logistic baselines → LightGBM → sequence models only if they beat LightGBM out of sample by a margin that survives the deflated Sharpe adjustment.
- **Explanations:** TreeSHAP top drivers rendered into plain language by templates. The LLM may paraphrase but cannot change facts or numbers.

## 6. Allocator (module 5): key decisions

- Gymnasium environment. Observation: signals, regime, microstructure features, positions, PnL, risk usage. Action: target weights (long-only through softmax; long/short through bounded outputs scaled to a gross-leverage cap).
- **The risk engine runs inside the simulator.** Actions are projected onto the risk-feasible set exactly as they will be live, so the policy cannot learn behavior that live risk would veto.
- Reward: differential Sharpe ratio, or log return minus drawdown and turnover penalties, net of modeled costs (spread, slippage, fees, funding, borrow, FX financing, latency, partial fills).
- Benchmarks it must beat **out of sample, after costs:** equal weight, inverse volatility, equal risk contribution, HRP, shrinkage mean-variance, and a signal-weighted heuristic (weight ∝ expected return / volatility, capped). If RL does not beat the best of them with statistical confidence across at least 10 seeds, the best benchmark ships instead.
- Robustness: regime-stratified training, stationary and block-bootstrap paths, regime-switching synthetic paths, and seed-variance reports (mean, standard deviation, worst seed).
- Execution RL agent: deferred. At retail size, broker algorithms (TWAP/VWAP, IBKR Adaptive) capture most of the benefit, and a slicing agent needs order-book data and live fills to calibrate.

## 7. Risk engine (module 6): specification summary

`evaluate(intent, snapshot) -> RiskDecision` is pure and deterministic and performs no I/O. The caller assembles the snapshot (positions, prices with quality flags, equity and high-water marks, limits, event calendar, operational state, kill switches); it is hashed and logged together with the decision.

Effective limit = min(platform hard cap, jurisdiction cap, risk-profile limit, user override). Profiles and users can only tighten limits; property-based tests check this for every limit.

Rule groups (each rule has a stable code such as `RISK_PER_TRADE_EXCEEDED`):

- **Per trade:** a stop is required; size comes from stop distance, `qty ≤ equity × r / (|entry − stop| × multiplier)`, using max(stop distance, estimated gap move) for instruments that gap (equities overnight, FX and crypto over weekends, scheduled events); position-size and notional caps; leverage caps by asset class; a price-band (fat-finger) check against a fresh reference price; lot and tick rounding that never rounds risk up.
- **Portfolio:** volatility targeting with a shrinkage covariance; 1-day 99% VaR and CVaR (historical and Cornish–Fisher); concentration by instrument, correlation cluster, asset class, sector, and currency exposure across all holdings; gross and net exposure caps.
- **Drawdown:** daily, weekly, and from-peak thresholds drive NORMAL → REDUCED (size multiplier) → HALTED (risk-reducing orders only) → manual reset with an audit entry. Re-entry after a halt is stepwise (for example 25% → 50% → 100% of normal size) once a cooling period has passed and monitors are green, because the legacy project showed that brakes without re-entry rules leave the portfolio under-invested through recoveries. Every backtest reports the PnL cost of each control by re-running without it.
- **Events:** blackout windows for new entries and pre-event exposure cuts around FOMC, ECB, BoE, and BoJ decisions, CPI, payrolls, OPEC+ meetings, and EIA releases (oil); weekend and holiday gap handling.
- **Operational:** stale-data halt; broker disconnect (stop new orders while broker-side stops stay in place); reconciliation break halts the account; global, per-user, and per-strategy kill switches; order-rate limits.

Proposed defaults, to confirm in module 6 (profiles tighten, never loosen):

| Limit | Platform cap | Conservative | Moderate | Aggressive |
|---|---|---|---|---|
| Risk per trade (equity lost at stop) | 1.0% | 0.25% | 0.5% | 1.0% |
| Portfolio volatility target (annualized) | 15% | 6% | 10% | 15% |
| Gross leverage (before regulatory caps) | 2.0× | 1.0× | 1.5× | 2.0× |
| Daily loss: reduce / halt | −2% / −3% | −1% / −1.5% | −1.5% / −2% | −2% / −3% |
| Weekly loss: reduce / halt | −4% / −6% | −2% / −3% | −3% / −4.5% | −4% / −6% |
| Drawdown from peak: reduce / halt | −10% / −15% | −5% / −8% | −8% / −12% | −10% / −15% |
| 1-day 99% CVaR | 3% | 1.5% | 2% | 3% |
| Max single-instrument weight | 20% | 10% | 15% | 20% |
| Max crypto exposure | 25% | 5% | 15% | 25% |

Regulatory caps (for example ESMA CFD leverage or NFA retail FX leverage) apply between the platform cap and the profile.

## 8. Backtesting and paper trading (module 7)

- An event-driven engine shared with live trading. A vectorized backtester is allowed for fast signal screening only, and a parity test keeps the two consistent on simple strategies.
- Fill model: a decision at snapshot time `t` fills at the next tradable price after `t + latency`, with spreads, slippage from the impact model, fees, funding (perps), borrow (shorts), FX financing, futures roll costs, and partial fills for sizes large relative to volume.
- Report: CAGR, volatility, Sharpe, Sortino, Calmar, max drawdown, turnover, hit rate, profit factor, cost drag, PnL attribution by asset class and signal, deflated Sharpe, PBO, and seed variance for RL, all net of costs.
- Stress windows: 2008 (equities, FX, and oil only, since crypto did not trade), the January 2015 CHF de-peg, the February 2018 volatility spike, the March 2020 COVID crash, April 2020 negative WTI, the 2022 rates shock plus LUNA (May) and FTX (November), and the August 2024 yen-carry unwind.
- **Paper trading has two legs.** (a) An internal paper broker fills on live market data using the backtest cost model; this measures model fidelity. (b) Broker paper, practice, and testnet accounts test API integration and operations. Testnet order books are thin and Alpaca paper fills are idealized, so neither is treated as ground truth for slippage.
- **Promotion gates.** Three months of daily-horizon trading is far too short to validate performance: the standard error of an annualized Sharpe ratio measured over three months is about 2. The gate therefore checks implementation fidelity: paper versus shadow-backtest tracking error, realized versus modeled slippage, fill rates, zero unexplained reconciliation breaks, all monitors green, a minimum trade count, and performance not significantly worse than expected. After that comes small live capital for you, and only then retail users.

## 9. Conversational layer (module 8)

- An `LLMProvider` interface (chat, tool calls, streaming). The first adapter is xAI Grok through its OpenAI-compatible API, and the model id is configuration.
- Whitelisted tools: `get_analysis(symbol)`, `get_macro_report()`, `get_portfolio()`, `explain_proposal(id)`, `propose_trade(symbol, side, size_hint, reason)`, `propose_flatten(scope)` ("close everything"), and `pause_trading(scope)`. Tool arguments are schema-validated and re-checked server-side against the user's identity, mode, and jurisdiction flags. `pause_trading` takes effect immediately because it only reduces risk; `propose_flatten` needs a confirmation tap.
- Recommendation cards (entry, stop, target, size, risk in money and percent, confidence, key drivers, invalidation condition) are rendered by templates from the proposal object.
- Guardrails: an output filter (no return promises, mandatory risk lines); refusal to raise limits; prompt-injection hygiene, meaning news and filings passed to the LLM are untrusted data and cannot trigger state-changing tools; per-user rate limits; AI disclosure (EU AI Act Art. 50(1)).
- Behavior monitors are deterministic rules on account activity: size increases after losses, trade-frequency spikes, repeated requests to raise limits, late-night activity bursts, and distress language. They suggest a pause; in auto mode they pause automatically and require a cooling-off period before resuming.
- Modes: (a) analysis only; (b) confirm every trade; (c) auto-trading within the user's limits, after explicit opt-in, 2FA, a knowledge check, and a cooling-off period (proposal: 72 hours). Mode (c) is off in every region until licensing is confirmed.
- Privacy: send the LLM the minimum (no names, account numbers, or keys); a data processing agreement with xAI; conversation logs retained under record-keeping rules and reconciled with deletion rights (GDPR, Kenya Data Protection Act 2019).

## 10. Security and operations (module 9, with basics from module 1)

- From day one: secrets outside the repository, an append-only hash-chained audit log, and feature flags.
- Broker credentials: OAuth where offered (Alpaca); otherwise trade-only keys, IP-allowlisted to the platform's egress addresses where the venue supports it. Envelope encryption (a per-user data key wrapped by a KMS or Vault key); decrypted only inside `trading-core`; never logged.
- **Trade-only keys are still dangerous.** An attacker holding them can trade victims' accounts, for example to pump an illiquid pair. Controls: instrument allowlist, notional caps, anomaly detection, per-user kill switch, and an immediate key-revocation flow.
- 2FA (TOTP or WebAuthn) for linking accounts, enabling auto mode, and changing limits; rate limiting; a penetration-test checklist before retail launch.
- Monitoring: feature drift (PSI), calibration drift (live Brier score), live-versus-backtest divergence, latency, and errors. Monitors feed the risk engine: drift moves it to REDUCED and stale data to HALTED.

## 11. Honest expectations

- Most candidate signals will fail validation, which is the process working. A diversified daily-horizon systematic book that nets a Sharpe ratio of 0.5–1.0 after costs would be a good outcome.
- The prior for the RL allocator is that it does not beat HRP, risk parity, or a signal-weighted heuristic out of sample after costs. We test that honestly and ship the benchmark if so.
- Regime labels mostly describe the present. They help with risk scaling more than with prediction.
- LLM sentiment cannot be fairly backtested on periods before the model's training cutoff, so its value will only be known from paper and live data.
- The hardest parts of the retail product are licensing, market-data redistribution rights, and broker API terms for multi-user access. Code is the easier part.

## 12. Jurisdiction flags (not legal advice; verify with local counsel)

### 12.1 Kenya (operator and first retail market)

| Area | What applies | Design consequence |
|---|---|---|
| Your own trading: US ETFs | Alpaca direct accounts for Kenyan residents are unconfirmed: its international live trading was invite-only, and Kenyan apps such as PandaPanda reach US stocks through Alpaca's Broker API. IBKR is the likelier direct route (verify) | Alpaca for paper trading and data; the execution adapter for live US ETFs is chosen after you confirm eligibility |
| Your own trading: FX and CFDs | Online forex is regulated by the Capital Markets (Online Foreign Exchange Trading) Regulations, 2017; the CMA publishes licensed brokers. OANDA's availability for Kenyan residents is unverified | OANDA practice for development; prefer a CMA-licensed broker for live FX/CFDs |
| Your own trading: crypto | The VASP Act 2025 has been in force since November 2025 (CBK and CMA); licensing awaits regulations, with a 12-month transition for existing providers | Spot only by default; venue choice revisited once licensing starts |
| Retail: general market analysis | Likely CMA territory once recommendations are made | Keep public content impersonal until licensed |
| Retail: personalized ideas with entry, stop, size (modes a and b) | CMA investment-adviser licensing; in February 2026 the CMA moved to bring robo-advisors and digital investment platforms into its licensing framework | Off for retail until licensed |
| Retail: auto-trading users' accounts (mode c) | CMA fund-manager or online-FX money-manager licence; VASP Act for crypto | Off for retail until licensed |
| A practical path | The CMA Regulatory Sandbox (since 2019) has admitted robo-advisory pilots: FourFront (2020), Waanzilishi/Ndovu (2021), Altree/Sortika (2022) | A limited sandbox pilot is the realistic first retail step |
| User data | Data Protection Act 2019: registration with the ODPC; safeguards for cross-border transfers (user context sent to xAI in the US); an impact assessment for profiling such as risk questionnaires | Minimize what reaches the LLM; keep a transfer record |
| AML | Proceeds of Crime and Anti-Money Laundering Act obligations once licensed; sanctions screening | KYC/AML hooks in module 9 |
| Channels | WhatsApp is the dominant messaging channel in Kenya; the WhatsApp Business API needs Meta business verification and template approval | Revisit channel priority before module 8 |

### 12.2 If you later serve US or EU users

| Feature | United States | European Union | Kenya |
|---|---|---|---|
| General market analysis to the public | Lower risk if impersonal (publisher-style); personalized content changes that | MiFID II separates general recommendations from personal recommendations (advice) | Likely CMA investment-adviser territory once recommendations are made |
| Personalized trade ideas with entry, stop, size (modes a and b) | Investment adviser registration (SEC or state); advice on futures or FX needs CTA registration (CFTC/NFA) unless exempt | Investment advice authorization (MiFID II); crypto advice needs MiCA CASP authorization | CMA investment-adviser licence; crypto advice falls under the VASP Act (CMA side) |
| Auto-trading users' accounts (mode c) | Discretionary investment adviser; CTA for futures and FX | Portfolio management authorization; MiCA portfolio management of crypto-assets | CMA fund-manager or online-FX money-manager licence; VASP Act for crypto |
| Retail FX | Only through registered FCMs/RFEDs; leverage capped at 50:1 majors, 20:1 others | Allowed; CFD and rolling-spot rules apply | Capital Markets (Online Foreign Exchange Trading) Regulations, 2017 |
| CFDs, including oil CFDs | Not available to US retail | Allowed under ESMA restrictions: leverage caps from 30:1 to 2:1, margin close-out, negative balance protection, risk warnings | Through CMA-licensed online FX brokers |
| Crypto perps | CFTC-regulated perps exist (Coinbase Financial Markets since July 2025; further CFTC approvals in May 2026); offshore venues and their testnets generally exclude US persons | Crypto derivatives are MiFID II instruments; retail access varies by venue | VASP Act 2025 in force since November 2025; licensing awaits regulations (CBK and CMA) |
| Day trading small accounts | Pattern-day-trader rule replaced by intraday margin standards (effective 4 June 2026, phase-in to October 2027) | not applicable | not applicable |
| LLM chatbot | State privacy laws; FTC unfair or deceptive practices | GDPR; AI Act Art. 50(1) disclosure, applicable since 2 August 2026 | Data Protection Act 2019 (registration with the ODPC) |
| Showing market data to users | Exchange and vendor redistribution licences, per-user fees | Same | Same |

Cross-cutting items: broker API terms for multi-user use (IBKR requires an approved third-party or advisor setup; Alpaca offers OAuth for apps); broker and product availability per country (verify OANDA and Alpaca availability for Kenyan residents); AML and sanctions screening even when the brokers perform KYC.

## 13. Module plan

Module 1 comes first in every ordering. The order after it is pending your confirmation. Recommendation: signals and RL have to be evaluated after costs and under the same limits they will face live, so the risk engine and the backtest core come before them:

1. Data layer (module 1)
2. Risk engine (module 6)
3. Engine core and backtester (module 7, part a)
4. Macro analytics (module 2)
5. Microstructure analytics (module 3)
6. ML signals (module 4)
7. Allocator (module 5)
8. Paper trading and dashboard (module 7, part b)
9. Conversational bot (module 8)
10. Security, compliance, and operations hardening, plus the launch checklist (module 9)

Each module ships with tests and a short report, then stops for approval.

### Module 1 scope

- `mats.core`: domain types, `Decimal` money and quantity, clock, ids, audit-event API.
- Calendars (US equities, CME energy, FX 24/5, crypto 24/7), decision-time snapshots, DST and holiday tests.
- Instrument master and the initial universe below.
- PIT store: Timescale schema and migrations, `as_of()` with revisions, raw archive, content-hashed Parquet snapshots.
- Connectors: Alpaca (US equities and ETFs, crypto, corporate actions), OANDA (FX), FRED/ALFRED, EIA (inventories, positional WTI futures, Brent spot), CFTC COT, CBOE VIX indices, CCXT (spot OHLCV; perp funding for analytics), DefiLlama (stablecoin supply). Individual futures contracts wait for IBKR or a paid vendor.
- Corporate actions, point-in-time universes, continuous back-adjusted futures.
- Quality monitors.
- Tests that run offline against recorded fixtures: availability-lag tests (COT, EIA, ALFRED vintages), future-perturbation tests on `as_of`, roll tests on synthetic contract chains, adjustment tests, calendar tests. Live connector tests are opt-in.

Initial universe, survivorship-safe without paid data: liquid ETFs (SPY, QQQ, IWM, EFA, EEM, TLT, IEF, LQD, HYG, GLD, USO, BNO, UUP, sector SPDRs); FX majors plus selected crosses (EUR/GBP, EUR/JPY, GBP/JPY, AUD/JPY); BTC and ETH spot; WTI and Brent through MCL/CL and BZ futures plus USO and BNO. Single stocks wait for survivorship-free data.

Start collecting perp open interest and order-book snapshots now: exchange APIs keep only short histories (Binance's open-interest history endpoint covers about 30 days), so those features otherwise need a paid vendor.

## 14. Assumptions (correct me where wrong)

- Horizon: 1–10 day swing with one daily decision cycle (decided).
- A solo operator first, with an account well under $1M, so market impact is small and spreads, fees, and funding dominate costs.
- Base currency USD. Long/short for FX and futures; long-only for equities, ETFs, and spot crypto at first; perps disabled.
- Python 3.12, uv, polars first (pandas where libraries require it), LightGBM, PyTorch, Stable-Baselines3 (RLlib only if distributed training becomes necessary), FastAPI, TimescaleDB, Redis, Prefect (lighter than Airflow for one operator), MLflow, Streamlit for the first dashboard.
- A single VM running Docker Compose at first.

## 15. Open questions

Answered on 2026-11-30: horizon (swing), jurisdiction (Kenya), data (free first), repository (PROJECT-QUANT). Still open:

1. **Module order after module 1.** Approve moving the risk engine and backtest core ahead of macro, signals, and RL?
2. **Broker eligibility.** Can you open live accounts at Alpaca and OANDA as a Kenyan resident, or should live execution plan on IBKR and a CMA-licensed FX broker?
3. **Paid data later.** Free tier now: Alpaca (historical consolidated bars older than 15 minutes; its real-time free feed is IEX only), OANDA practice candles, FRED/ALFRED, EIA, CFTC, CBOE, exchange APIs through CCXT, DefiLlama. Upgrade candidates when budget allows: survivorship-free US equities (Sharadar on Nasdaq Data Link, EODHD, or Norgate, whose updater runs on Windows), futures and order-book history (Databento), crypto order-book, funding, and liquidation history (Tardis.dev, CoinGlass, Coinalyze), an economic calendar with consensus (Trading Economics), timestamped news, and options data for gamma (ORATS, Cboe DataShop).
4. **Defaults in use unless you object:** perps disabled; long-only equities and spot crypto; USD base; the risk-limit table in §7; a 16:30 ET daily decision; Prefect; Streamlit; the name MATS. Channel priority (Telegram, WhatsApp, web) is revisited before module 8.

## References (regulatory facts checked 2026-11-30)

- Kenya VASP Act 2025: [CBK public notice](https://www.centralbank.go.ke/uploads/press_releases/665231223_Public%20Notice%20on%20the%20Virtual%20Assets%20Service%20Providers%20Act%202025.pdf), [EY summary](https://taxnews.ey.com/news/2025-2314-kenya-enacts-virtual-asset-service-providers-act-2025-a-new-regulatory-era), [Chambers 2026 guide](https://chambers.com/practice-guides/guides/blockchain-crypto-assets-2026/kenya/law-and-practice)
- US day-trading margin change: [FINRA Regulatory Notice 26-10](https://www.finra.org/rules-guidance/notices/26-10), [Federal Register notice](https://www.federalregister.gov/documents/2026/04/17/2026-07485/self-regulatory-organizations-financial-industry-regulatory-authority-inc-notice-of-filing-of)
- US crypto perps: [CoinDesk, 28 May 2026](https://www.coindesk.com/policy/2026/05/28/u-s-cftc-opens-crypto-perp-door-with-approval-of-first-regulated-firm), [The Block, 29 May 2026](https://www.theblock.co/news/regulation/2026-05-29-cftc-opens-door-for-crypto-perpetual-future-contracts-in-us-as-coinbase-kalshi-move-forward-403040)
- EU AI Act Art. 50: [Ropes & Gray](https://www.ropesgray.com/en/insights/viewpoints/102nfqm/you-talkin-to-me-operationalising-the-eu-ai-acts-transparency-obligations), [Morgan Lewis](https://www.morganlewis.com/ru/blogs/sourcingatmorganlewis/2026/08/eu-ai-acts-transparency-rules-what-went-into-effect-on-2-august)
- Alpaca and Kenya: [Alpaca on PandaPanda](https://alpaca.markets/blog/how-pandapanda-is-bridging-the-gap-between-kenyan-investors-and-global-markets-with-alpaca/), [Alpaca non-US live-trading beta](https://alpaca.markets/blog/non-us-live-trading-beta), [Alpaca country support](https://alpaca.markets/support/countries-alpaca-is-available)
- CMA Regulatory Sandbox and robo-advisors: [CMA sandbox policy guidance note](https://www.cma.or.ke/download/36/policy-guidance-notes/4332/regulatory-sandbox-policy-guidance-note-march-2019-final.pdf), [Sortika admission](https://www.capitalfm.co.ke/business/2022/10/cma-admits-sortika-app-to-the-regulatory-sandbox), [CMA sandbox impact report 2024](https://cma.or.ke/download/74/sandbox-reports/5537/capital-market-authority-regulatory-sandbox-impact-report-2024.pdf), [Finance Magnates on robo-advisory permits (Feb 2026)](https://www.financemagnates.com/fintech/kenyas-cma-widens-regulatory-net-with-robo-advisory-permits/)
