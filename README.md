# PROJECT-QUANT — agentic reinforcement-learning ETF paper trader

A multi-agent, PPO-based portfolio system for a retail account, built to the project's
six-step brief, with a paper-trading web app that runs the same trained policy in the
browser. **Simulation and paper trading only. It places no real orders.**

> **Status of this repository.** The original Python package (`aqts/`), the web app
> (`app/`), the tests (`tests/`) and the write-ups (`docs/`) were never committed, so the
> original scripts in `scripts/` cannot run. What is here: the data, the trained weights,
> the original results, and **`sim/`, an offline rebuild of the simulator that runs**
> (see [Run the simulation](#run-the-simulation)).

## Result in one paragraph

On 358 held-out weeks (2020 to 2026-11-06) the shipped system returned 5.7% a year at
10.9% volatility: Sharpe 0.29, maximum drawdown −22.4%. That is **worse than simple
benchmarks**: buy-and-hold SPY scored 0.65, equal weight 0.54, and the gap to equal
weight is statistically distinguishable from zero (−0.25, 95% interval −0.43 to −0.06).
The learned policy adds nothing measurable over the rule-based agents around it (−0.02
against the no-RL control, interval −0.08 to +0.04), PPO-LSTM is no better than plain
PPO, and removing the Risk Agent raises test Sharpe to 0.48 because the risk limits
(drawdown brake, volatility cap, tail-loss cap) kept the portfolio under-invested in the
recoveries after the 2020 and 2022 sell-offs. This matches the SSRN literature the
project reviewed: rigorous tests find no reliable edge for RL allocators over
buy-and-hold. Full original numbers: [`results/evaluation.json`](results/evaluation.json).

## What is here

| Path | Contents |
|---|---|
| `sim/` | **Offline rebuild of the simulator** (runs): data, costs, engine, benchmarks, agents, runner, report |
| `results/sim/` | Rebuild output: [`simulator.html`](results/sim/simulator.html) (interactive simulator, one file), [`report.html`](results/sim/report.html) (chart and tables), [`REPORT.md`](results/sim/REPORT.md), `simulation.json` |
| `data/raw/` | Alpha Vantage weekly bars for 14 ETFs and 3-month / 10-year Treasury yields |
| `data/processed/` | data-quality report |
| `models/` | trained PPO and PPO-LSTM weights (main runs, ablations, sensitivity runs) |
| `results/` | original per-run logs, pilot runs, architecture choice and `evaluation.json` |
| `scripts/` | original training, evaluation, report and app scripts (need the missing `aqts/` package) |

Not in the repository: `aqts/`, `app/`, `tests/`, `docs/`, and the data for two of the 16
ETFs (XLV, XLY). Neither ETF is in the 10-ETF core universe the system trades.

## Run the simulation

Needs Python 3 with `numpy` and `pandas`. It uses only files in this repository: no
network calls, no API keys.

```bash
pip install numpy pandas
```
```bash
python -m sim.run && python -m sim.report
```

This writes `results/sim/` and prints the test-period results and the next week's
paper-trading decision. Open `results/sim/report.html` in a browser for the chart.

### Interactive simulator

`results/sim/simulator.html` is the simulator as a web page. Download it and open it in
a browser: it works offline, with the prices and the engine inside the one file.

- **Period and strategy**: test, validation, training or the full 2005–2026 history, or
  any range of years; the multi-agent system or any of the six benchmarks; any starting
  capital.
- **Agent settings**: prediction tilt, the Risk Agent and each of its limits (drawdown
  brake, volatility cap, tail-loss cap, maximum weight), the no-trade band and trading
  costs. Every change reruns the whole period at once.
- **Charts**: account value and drawdown against buy & hold SPY, equal weight and the
  shipped PPO-LSTM system, with the weeks the drawdown brake was on shaded.
- **Week by week**: play, step or click the chart to open a week: holdings, the market
  regime, which risk limits fired, and the orders filled at the next open. With the period
  ending at the last week of data it also shows the next decision.
- **Tables**: every strategy on the chosen period, the Risk Agent log and the weekly values.

The page runs a JavaScript copy of the engine and agents (`sim/web/engine.js`), which
matches the Python rebuild to within 1e-13 a week on all 18 checked runs. The regime
probabilities and prediction scores come from the Python run. To rebuild the page after
changing `sim/`:

```bash
python -m sim.run && python -m sim.build_web && node sim/web/parity.cjs
```

`sim.build_web` also writes `sim/web/dist/` (page, engine and data as separate files) for
hosting on a web server.

### How the rebuild was checked

| Part | Against the original `results/evaluation.json` |
|---|---|
| Data, timing (decide at the close, fill at the next open), metrics | Exact: same periods (579 / 156 / 358 weeks), same Sharpe, Sortino and drawdown definitions |
| Six benchmarks | Match to four decimals on validation and test (buy & hold SPY test Sharpe 0.6474 in both); trend rule within 0.002 |
| Trading costs | Fitted to the costs implied by the committed benchmark curves |
| Agents-only pipeline (drawdown brake, volatility cap, tail-loss cap) | Test Sharpe 0.305 vs 0.306. The risk settings were fitted to the committed results, so this is not an independent check |
| Regime agent (HMM) and prediction agent (ridge) | Similar to the originals, not identical |
| Trained PPO-LSTM policy | **Not run**: the code that built its inputs is missing, so the saved weights cannot be fed correctly. Its weekly test results are replayed from `evaluation.json` |

### Rebuild results (test period 2020-01 to 2026-11, 358 weeks)

| Strategy | Return / yr | Sharpe | Max drawdown |
|---|---:|---:|---:|
| Buy & hold SPY | 14.3% | 0.65 | −31.8% |
| Rebuilt agents without the Risk Agent | 10.7% | 0.54 | −28.2% |
| Equal weight, buy & hold | 9.9% | 0.53 | −23.8% |
| Rebuilt agents with prediction tilt | 6.7% | 0.35 | −26.5% |
| Shipped PPO-LSTM system (original, replayed) | 5.7% | 0.29 | −22.4% |

The rebuild reaches the same conclusion as the original study. All tables:
[`results/sim/REPORT.md`](results/sim/REPORT.md).

## Design in brief

- **Universe**: 16 index ETFs in the original (14 committed), weekly bars, 2004–2026;
  the system trades a 10-ETF core (SPY, QQQ, IWM, EFA, EEM, TLT, IEF, GLD, VNQ, XLE).
  Train to 2016, validate 2017–2019, test 2020 onward.
- **Agents**: Data Management, Market Research and Prediction (ridge), Market Regime
  (3-state HMM, forward-filtered), PPO policy (shared per-asset scorer, optional LSTM),
  Portfolio Allocation, Risk Management (hard limits, independent of the reward),
  Execution and Routing (three stylised retail routes plus square-root impact),
  Coordination (fixed precedence, audit trail).
- **One decision cycle** for training, back-tests and the app, after
  [NautilusTrader](https://github.com/nautechsystems/nautilus_trader); replay-style fill
  model with explicit impact and delay terms, after
  [hftbacktest](https://github.com/nkaz001/hftbacktest).
- **Reward**: `R_p − λ·TC − β·Risk`, Risk = ex-ante weekly variance.

## Original scripts

These need the `aqts/` package, `app/` and `tests/`, which are not in the repository.
If you still have those files, add them at the repository root and these run as before:

```bash
pip install -r requirements.txt
python scripts/evaluate.py && python scripts/make_report.py     # uses the committed models
python scripts/export_app.py --models lstm_s0 lstm_s1 lstm_s2 lstm_s3 lstm_s4
node tests/parity.mjs && python tests/test_no_lookahead.py
python scripts/build_app.py                                      # then open app/index.html
```

Retraining everything: `./scripts/run_experiments.sh`.

## Limits

Small sample for RL (about 580 training weeks); weekly bars with a modelled, partly
assumed execution layer; ETF list chosen with hindsight; one test path, now examined.
The rebuild in `sim/` approximates the missing code and does not run the trained policy.
Historical simulation results are not evidence of future profit. Not investment advice.
