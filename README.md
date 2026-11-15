# PROJECT-QUANT — agentic reinforcement-learning ETF paper trader

A multi-agent, PPO-based portfolio system for a retail account, built to the project's
six-step brief, with a paper-trading web app that runs the same trained policy in the
browser. **Simulation and paper trading only. It places no real orders.**

## Result in one paragraph

On 358 held-out weeks (2020 to 2026-11-06) the shipped system returned 5.7% a year at
10.9% volatility: Sharpe 0.29, maximum drawdown −22.4%. That is **worse than simple
benchmarks**: buy-and-hold SPY scored 0.65, equal weight 0.54, and the gap to equal
weight is statistically distinguishable from zero (−0.25, 95% interval −0.43 to −0.06).
The learned policy adds nothing measurable over the rule-based agents around it (−0.02
against the no-RL control, interval −0.08 to +0.04), PPO-LSTM is no better than plain
PPO, and removing the Risk Agent raises test Sharpe to 0.48 because the risk limits
(drawdown brake, volatility cap, tail-loss cap) kept the portfolio under-invested in the
recoveries after the 2020 and 2022 sell-offs. This matches
the SSRN literature reviewed in `docs/02`: rigorous tests find no reliable edge for RL
allocators over buy-and-hold. Full tables: [`docs/04_results.md`](docs/04_results.md).

## What is here

| Path | Contents |
|---|---|
| `aqts/` | Python package: data agent, features, regime / prediction / allocation / risk / execution agents, coordinator, Gymnasium environment, PPO policy, metrics, benchmarks |
| `scripts/` | training grid, evaluation, report generation, app export and build |
| `app/` | `engine.js` (JavaScript mirror of the decision cycle), `app.html`, built `index.html` |
| `tests/` | Python-vs-JavaScript parity test, no-look-ahead test |
| `data/raw/` | Alpha Vantage weekly ETF bars and Treasury yields, with provenance |
| `models/`, `results/` | trained weights, per-run logs, `evaluation.json` |
| `docs/01_system_design.md` | how each of the six steps is implemented; assumptions and their sources |
| `docs/02_ssrn_literature_review.md` | findings from SSRN-hosted papers (92-paper table), with `docs/research_notes/` behind it |
| `docs/03_experiment_log.md` | protocol, every trial counted, how to reproduce, verification |
| `docs/04_results.md` | generated results tables |

## Design in brief

- **Universe**: 16 index ETFs, weekly bars, 2004–2026. Train to 2016, validate 2017–2019,
  test 2020 onward.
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

## Run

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
Historical simulation results are not evidence of future profit. Not investment advice.
