# Data dictionary

Every stored row has an `event_time` (the moment or period the fact describes), an `available_at` (when our live pipeline would have had it), a `revision`, and `quality_flags`. Research, backtests, and live code read only through `*_as_of(t)`, which returns the latest revision with `available_at <= t`.

Availability rules err late: a late timestamp withholds information, an early one leaks it. Rules marked **verify** are conservative guesses to be tightened with arrival times logged during paper trading.

## Revisions

| Mode | Used for | Behavior |
|---|---|---|
| Corrections (default) | Market data and sources without vintage history | A changed value becomes a new revision visible from `ingested_at`; history is never rewritten |
| Vintages | FRED/ALFRED only | Each published vintage keeps its own publication time; a changed value for an existing vintage is treated as a late correction |

Rows from sources without vintages carry the `REVISION_RISK` flag: their history may silently include later revisions.

## Price bars (`bars`)

| Instruments | Source | Interval | `event_time` | `available_at` | Notes |
|---|---|---|---|---|---|
| 22 US ETFs (`ETF:*`) | Alpaca market data (free plan, historical consolidated feed) | `1d` | XNYS session close: 16:00 ET, 13:00 ET on half days | close + 20 min | Unadjusted prices; Alpaca stamps bars at session start (midnight ET), converted to the close |
| 11 FX pairs (`FX:*`) | OANDA practice v20 | `1h` | candle start + 1 h | + 1 min | Mid OHLC; `bid_close`/`ask_close` for spreads; volume is OANDA's tick count; only `complete` candles |
| `CRYPTO:BTC_USD`, `CRYPTO:ETH_USD` | Coinbase via CCXT (Alpaca and Kraken mapped as alternatives) | `1h` | candle start + 1 h | + 2 min | Open candle dropped |
| `CRYPTO:BTC_USDT`, `CRYPTO:ETH_USDT` | Binance via CCXT | `1h` | candle start + 1 h | + 2 min | USDT is its own exposure; Binance rejects US IP addresses |

Daily bars for 24-hour markets are built from hourly bars by `align_to_decisions`, so they close exactly at the 16:30 ET decision time and include only bars that had arrived by then.

## Corporate actions (`corporate_actions`)

| Source | `available_at` | Use |
|---|---|---|
| Alpaca `/v1/corporate-actions` (forward splits, reverse splits, cash dividends) | ex-date 00:00 ET (this endpoint has no declaration date) | `adjusted_bars(as_of)` applies only actions whose ex-date has passed; level features use the raw columns |

## Observations (`observations`)

| Series id | Source | `event_time` | `available_at` | Vintages | Notes |
|---|---|---|---|---|---|
| `FRED:<id>` (see `configs/sources/fred.yaml`) | FRED/ALFRED API | observation date 00:00 UTC (FRED dates periods by their start) | vintage date at the release time plus lag (08:30 ET + 2 h for CPI, payrolls, claims); end of day ET when unknown | yes | Early history predating ALFRED coverage appears late (safe); DTWEXBGS is a free proxy, not DXY |
| `EIA:WCESTUS1`, `EIA:W_EPC0_SAX_YCUOK_MBBL`, `EIA:WGTSTUS1`, `EIA:WDISTUS1` | EIA API v2 weekly stocks | week-ending Friday 00:00 UTC | Wednesday 10:30 ET after the week; Thursday 12:00 ET when Monday–Wednesday holds a federal holiday | no | `REVISION_RISK` |
| `EIA:RCLC1`..`EIA:RCLC4` | EIA API v2 NYMEX futures by position | settlement, 14:30 ET | 17:00 ET on the Wednesday after the observation's week (**verify**) | no | Positional: map to contracts with `positional_to_contracts` and the CL expiry rule; macro features only |
| `EIA:RWTC`, `EIA:RBRTE` | EIA API v2 spot prices | date 00:00 UTC | same weekly rule (**verify**) | no | Brent futures are not free; Brent exposure is via BNO |
| `COT:<code>:<field>` (fields `OPEN_INTEREST`, `NONCOMM_LONG`, `NONCOMM_SHORT`, `NONCOMM_NET`, `COMM_NET`) | CFTC public reporting (Socrata `6dca-aqww`, legacy futures only) | report date (Tuesday) 00:00 UTC | Friday 15:30 ET; next federal business day after Friday when a holiday falls Wednesday to Friday | no | Codes in `configs/sources/cftc.yaml` (**verify** new codes) |
| `CBOE:VIX`, `CBOE:VIX9D`, `CBOE:VIX3M`, `CBOE:VIX6M` | Cboe daily history CSVs (`cdn.cboe.com` redirects to `cdn-api.cboe.com`) | NYSE close + 15 min (16:15 ET, 13:15 ET on half days) | 09:00 ET next calendar day (**verify**) | no | The files include rows for US market holidays (extended-hours values); these carry `OFF_SESSION` |
| `DEFILLAMA:STABLECOIN_SUPPLY_USD` | DefiLlama stablecoins API | day 00:00 UTC | + 24 h | no | Backfilled and re-attributed without vintages |
| `FUNDING:<EXCHANGE>:<symbol>` | Exchange via CCXT | funding time | + 1 min | n/a | Analytics only; perpetual trading is disabled |

## Calendars

| Name | Used by | Session close (daily bar end) | Notes |
|---|---|---|---|
| `XNYS` | US ETFs | 16:00 ET (13:00 half days) | `exchange_calendars`; sessions from 1993 |
| `FX24X5` | FX | 17:00 New York | Week: Sunday 17:00 to Friday 17:00; 25 December and 1 January not expected |
| `CRYPTO24X7` | Crypto | 00:00 UTC next day | |
| `CME_ENERGY` | CL, MCL | 14:30 ET settlement | Settlement days approximated by NYSE sessions (no settlement on abbreviated Globex holiday sessions) |

## Known biases and limitations

- **Universe hindsight:** the ETF list was chosen in 2026. Point-in-time seasoning prevents trading anything before 60 bars of its history were available, but the choice of survivors remains a bias.
- **No single stocks:** free equity data is survivorship-biased; single stocks wait for a survivorship-free source.
- **Alpaca eligibility:** whether Kenyan residents can open live Alpaca accounts is unconfirmed; Alpaca serves here as a data and paper-trading source.
- **Futures:** individual contract history is not free; the WTI curve comes from EIA's weekly-published positional series and is not tradable on a daily cycle.
- **Live validation (2026-11-30):** CFTC COT, Cboe, DefiLlama, Coinbase, and Kraken parsers pass against live responses. FRED, EIA, Alpaca, and OANDA parsers are tested only against documentation-derived payloads until keys are configured; `tests/integration/test_connectors_live.py` (opt-in with `MATS_LIVE_TESTS=1`) covers them.
- **CCXT and proxies:** CCXT ignores proxy environment variables by default; `make_exchange` turns that on so corporate or sandbox proxies are honored.
