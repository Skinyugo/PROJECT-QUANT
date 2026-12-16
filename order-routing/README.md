# RL Smart Order Routing

Implementation of the project proposal **"Machine learning-driven project to improve
quantitative finance operation"** (BSCLMR154723). It builds a reinforcement-learning
smart order router that cuts the implementation shortfall of large institutional equity
orders across fragmented venues, and tests it against industry benchmarks with
statistics suited to financial time series.

**Using VS Code?** Open this folder and follow [START_HERE.md](START_HERE.md): one-time
setup, then run and debug configurations that generate the simulated output offline.

Run everything from this `order-routing/` folder:

```
pip install -r requirements.txt
python -m pytest                              # 14 tests, ~10 s
python simulate.py                            # simulate one order -> output/ (tables + charts)
python simulate.py --batch 300                # many random orders, mean costs with 95% CIs
python scripts/run_experiments.py --quick     # smoke run of the whole study, ~3 min
python scripts/run_experiments.py             # full study, ~30-60 min on 4 CPU cores
python scripts/export_app.py --check          # rebuild the offline app + parity test
```

The full study writes `results/report.md` (tables, figures, statistical tests), CSV
tables, figures and the trained model to `results/`.

## Interactive app (works offline)

`app/order_routing_sim.html` is a single self-contained page: download it and open it
in any browser, with no internet connection, no server and no accounts or API keys. It runs
the simulator and the trained PPO router in the browser. You can:

* set an order (market regime, buy or sell, size as % of daily volume, time to
  complete, start time, market scenario number) and see every strategy trade the same
  market: costs, fill speed, price path, fills by venue and step, cost breakdown, and
  the router's decision at each step with its confidence;
* run a batch of hundreds of random orders and compare mean costs with 95% intervals.

It is built by `scripts/export_app.py`, which inlines `app/engine.js` (a JavaScript port
of the simulator, environment, benchmarks and network) and the trained weights into
`app/template.html`. With `--check` it replays Python test scenarios in Node.js with the
same random numbers and checks every strategy's cost matches; the port agrees with
Python to about 1e-12 bps. In the browser, scenario numbers draw a different random stream
from Python's, so the markets differ from the study's, but the model and rules are identical.

## How the proposal maps to the code

| Proposal item | Where |
|---|---|
| Obj. 1: SOR as a Markov Decision Process | `rlsor/env/execution_env.py`: 26-feature state, (size, venue, order type) action, exact IS reward |
| Obj. 2: PPO with recurrent network | `rlsor/agents/networks.py` (MLP → GRU, skip connection, factorised heads), `rlsor/agents/ppo.py` |
| Obj. 3: realistic market simulator | `rlsor/market/simulator.py`: venues, LOB depth, impact, dark pools, latency, strategic response |
| Obj. 4: robustness to non-stationarity | domain randomization (`market/calendar.py`), policy-smoothness regulariser (`ppo.py`), online regime detector and online dark-pool fill/markout estimates (`env/regime_detector.py`, env features) |
| Obj. 5: metrics and statistical tests | `evaluation/metrics.py` (IS, VWAP slippage, fill rate, CVaR, cost decomposition), `evaluation/stats.py` (Diebold-Mariano with Newey-West SE, stationary bootstrap, Holm, Wilcoxon) |
| Obj. 6: benchmarks | `agents/baselines.py`: TWAP, VWAP, POV, Almgren-Chriss, rule-based SOR, supervised-ML signal router |
| Obj. 7: economic significance, capacity | `evaluation/economics.py`: $ savings by AUM/turnover, savings by order size and horizon, inference latency |
| Scope: 2018-2023, COVID, meme stocks | `market/calendar.py`: business-day calendar with stylised regimes; chronological train (2018-21) / validation (2022 H1) / test (2022 H2-2023) split |
| Scope: NYSE, Nasdaq, CBOE + dark pools | `config.py` `DEFAULT_VENUES`: 3 lit venues (one inverted fee) + 2 dark pools with different fill/adverse-selection profiles |
| Scope: 1-20% ADV, 5 min-4 h | `TaskConfig` (orders needing >35% of market volume are rejected as unrealistic) |
| RQ1-RQ7 | each has a section in the generated `results/report.md` |

## The market simulator

Time moves in 30 decision steps per parent order (10 s to 8 min each, depending on the
horizon). Each step aggregates the interval's order flow. It models:

* **Venues.** Shared NBBO; each lit venue has its own queue length, maker/taker fees
  (including an inverted taker-rebate venue) and latency. Two midpoint dark pools: one
  fills often but trades against informed flow more, one fills rarely but cleanly.
* **Order book signals.** A latent order-book imbalance predicts the next return
  (correlation ~0.15-0.30 by regime, Cont et al. 2010); venues show noisy views of it.
* **Order flow.** Self-exciting (discrete Hawkes) volume, U-shaped intraday profile, jumps.
* **Impact.** Book walking and depth depletion that recovers at a regime-specific rate
  (temporary), a decaying propagator (transient) and the square-root law on
  information-weighted volume (permanent; passive and dark fills leak less information).
* **Strategic interaction.** Other traders detect sustained participation above ~15%
  and trade ahead of it, which moves prices and drains contra liquidity. Switching this
  off (`impact_feedback: false`) gives the price-taker simulator the proposal critiques.
* **Latency.** Quotes fade with probability rising in venue latency; spraying venues
  with different latencies triggers extra fading (latency arbitrage).
* **Adverse selection.** Informed traders appear in dark pools; their information moves
  the price whether or not we trade, and a fill against them is followed by an adverse move.
* **Regimes.** calm / normal / volatile / stressed / meme, plus an out-of-sample `flash`
  regime outside every training range. Parameters drift slowly day to day and can switch
  within an order.

Every scenario draws its random numbers from its own seed, so all strategies face the
same market noise (common random numbers). This makes the paired comparisons sharp.

## The agent

* **Action**: size (0, 0.5, 1, 1.5, 2 or 3 × the neutral rate of remaining shares / steps
  left), route (NYSE, NASDAQ, CBOE, DARK_A, DARK_B or spray across lit venues), style
  (passive post / midpoint rest, or aggressive take / dark ping then sweep).
  The final step always sweeps whatever is left; shares still unfilled after that pay a
  100 bps opportunity-cost penalty.
* **Reward**: per-step IS increments that add up exactly to the order's implementation
  shortfall (a unit test checks this). For training only, the known exogenous price
  noise × pre-trade inventory is added as a control variate. It has zero mean under
  every policy, so it does not change what is optimal, and it halves reward variance.
* **Training**: recurrent PPO over whole orders, GAE, clipped value loss, entropy
  annealing, a KL smoothness penalty between the policy at a state and at a slightly
  perturbed state, domain randomization, and checkpoint selection on the 2022 H1
  validation period.

## Using real data

The proposal planned commercial order-book data. `rlsor/data/calibration.py` loads
LOBSTER message/orderbook files and estimates volatility, spread, depth, imbalance
persistence and predictive power, flow self-excitation and jump frequency, then turns
them into a `RegimeParams`. Fitting one set per month and putting those in the calendar
gives a data-driven regime history in place of the stylised one.

## Changes from the proposal

* **No Ray RLlib.** PPO is written directly in PyTorch (~250 lines), which keeps it
  readable and runs on a laptop. The trainer is self-contained, so wrapping the env for
  RLlib is easy if distributed training is needed.
* **Simulated data.** No licensed feed was available, so results come from the
  calibrated simulator (see caveats in the report). The calibration module is the
  bridge to real data.
* **Single-order execution.** The proposal names multi-asset portfolio execution as a
  research gap; it is outside the stated scope and left as an extension.

## Layout

```
rlsor/
  config.py                 venues, regimes, market/task/training settings
  factory.py                wiring of calendar, samplers and environments
  market/calendar.py        2018-2023 regime calendar, scenario sampler, randomization
  market/simulator.py       multi-venue LOB market simulator
  env/execution_env.py      MDP environment + cost accounting
  env/regime_detector.py    CUSUM regime-change detector
  agents/networks.py        recurrent actor-critic
  agents/ppo.py             PPO trainer, policy wrapper, save/load
  agents/baselines.py       TWAP, VWAP, POV, Almgren-Chriss, heuristic SOR, ML signal
  evaluation/               metrics, statistics, economics, plots, runner
  data/calibration.py       LOBSTER loader and parameter estimation
simulate.py                 simulate one order or a batch → output/ (CSV + charts)
open_app.py                 open the offline interactive app in the browser
scripts/run_experiments.py  full study → results/report.md
scripts/train.py            train one agent
scripts/evaluate.py         evaluate a saved agent on any period / regime
scripts/export_app.py       build the offline interactive app
app/                        engine.js (JS port), template.html, parity_check.js,
                            order_routing_sim.html (the built app)
configs/default.yaml        study configuration
.vscode/                    VS Code run configurations, tasks and settings
setup_env.bat / .sh         one-time environment setup (Windows / macOS, Linux)
tests/                      unit tests
```
