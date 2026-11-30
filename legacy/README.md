# Legacy projects

## `etf-ppo-v1/`

The earlier PPO-based ETF paper trader, moved here unchanged from the repository root when MATS work started (branch `module-1-data-layer`). Its own README describes the system and its results.

What it established, and how MATS uses it:

- On 358 held-out weeks the RL system's Sharpe ratio was 0.29, below buy-and-hold SPY (0.65) and equal weight (0.54). MATS therefore treats "RL beats simple allocators" as a hypothesis to test, with the best benchmark shipping by default.
- Removing its risk agent raised test Sharpe to 0.48, because the drawdown brake and volatility cap kept the portfolio under-invested during the 2020 and 2022 recoveries. The MATS risk engine keeps hard limits, but every backtest also reports the cost of each control, and drawdown halts come with explicit re-entry rules.

The repository does not contain the code that produced those results: the README references an `aqts/` package, `app/`, `tests/`, and `docs/` (including the literature review and experiment log) that were never committed, so `scripts/` cannot run as they are. If you still have those files, add them under `legacy/etf-ppo-v1/`.
