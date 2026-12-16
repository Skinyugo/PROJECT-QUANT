from dataclasses import replace

import numpy as np
import pytest
import torch

from rlsor.agents.baselines import TWAP, VWAP, AlmgrenChriss, HeuristicSOR, POV
from rlsor.agents.networks import ActorCritic
from rlsor.agents.ppo import PPOTrainer, RLPolicy
from rlsor.config import Config
from rlsor.data.calibration import estimate_params, synthetic_lobster, to_regime
from rlsor.env.execution_env import OBS_DIM, ExecutionEnv
from rlsor.evaluation import stats
from rlsor.evaluation.runner import run_strategy
from rlsor.factory import scenarios, train_envs
from rlsor.market.calendar import build_calendar


@pytest.fixture(scope="module")
def cfg():
    return Config()


@pytest.fixture(scope="module")
def scs(cfg):
    return scenarios(cfg, cfg.train.val_period, n=40, seed=3)


def test_calendar_has_known_regimes():
    cal = build_calendar()
    covid = cal[(cal.date >= "2020-03-02") & (cal.date <= "2020-03-31")]
    assert (covid.regime == "stressed").all()
    assert (cal[(cal.date >= "2021-01-26") & (cal.date <= "2021-02-04")].regime == "meme").all()


def test_rewards_sum_to_implementation_shortfall(cfg, scs):
    env = ExecutionEnv(cfg)
    rng = np.random.default_rng(0)
    for sc in scs[:15]:
        obs = env.reset(sc)
        assert obs.shape == (OBS_DIM,) and np.isfinite(obs).all()
        total, done = 0.0, False
        while not done:
            a = [rng.integers(d) for d in env.action_dims]
            obs, r, done, info = env.step(a)
            total += r
        s = info["summary"]
        assert -total == pytest.approx(s["is_bps"], abs=1e-6)
        parts = sum(s[k] for k in ["spread_bps", "fees_bps", "timing_bps", "transient_bps",
                                   "permanent_bps", "strategic_bps", "info_bps", "opportunity_bps"])
        assert parts == pytest.approx(s["is_bps"], abs=1e-6)
        assert 0 <= s["fill_rate"] <= 1 + 1e-9


def test_common_random_numbers(cfg, scs):
    """Two runs of the same strategy on the same scenario are identical."""
    env = ExecutionEnv(cfg)
    a = run_strategy(env, TWAP(), scs[:5])["is_bps"].to_numpy()
    b = run_strategy(env, TWAP(), scs[:5])["is_bps"].to_numpy()
    np.testing.assert_allclose(a, b)


def test_price_taker_has_no_impact(cfg, scs):
    c2 = replace(cfg, market=replace(cfg.market, impact_feedback=False))
    d = run_strategy(ExecutionEnv(c2), TWAP(), scs[:10])
    assert d["permanent_bps"].abs().max() < 1e-9
    assert d["strategic_bps"].abs().max() < 1e-9


def test_baselines_complete_orders(cfg, scs):
    env = ExecutionEnv(cfg)
    for s in [TWAP(), VWAP(), POV(), AlmgrenChriss(1.5), HeuristicSOR()]:
        d = run_strategy(env, s, scs[:10])
        assert d["fill_rate"].mean() > 0.9, s.name


def test_bigger_orders_cost_more(cfg):
    """Square-root impact: 15% ADV orders cost more than 1.5% ADV orders."""
    env = ExecutionEnv(cfg)
    base = scenarios(cfg, cfg.train.val_period, n=60, seed=9)
    small = [replace(s, pct_adv=0.015, horizon=120.0) for s in base]
    large = [replace(s, pct_adv=0.15, horizon=120.0) for s in base]
    assert run_strategy(env, TWAP(), large)["is_bps"].mean() > \
        run_strategy(env, TWAP(), small)["is_bps"].mean()


def test_network_shapes():
    net = ActorCritic(OBS_DIM, (6, 6, 2), hidden=32)
    logits, v, h = net(torch.zeros(4, 7, OBS_DIM))
    assert [l.shape for l in logits] == [(4, 7, 6), (4, 7, 6), (4, 7, 2)]
    assert v.shape == (4, 7) and h.shape == (1, 4, 32)


def test_ppo_runs_one_iteration(cfg):
    c = replace(cfg, train=replace(cfg.train, episodes_per_iter=4, minibatch_episodes=2,
                                   hidden=16, epochs=1))
    tr = PPOTrainer(c, train_envs(c, 4), log=lambda m: None)
    tr.train(iterations=1)
    assert len(tr.history) == 1
    env = ExecutionEnv(c)
    d = run_strategy(env, RLPolicy(tr.net), scenarios(c, c.train.val_period, n=2, seed=1))
    assert len(d) == 2


def test_newey_west_matches_iid_for_white_noise():
    x = np.random.default_rng(0).standard_normal(5000)
    assert stats.newey_west_se(x, lags=0) == pytest.approx(x.std() / np.sqrt(len(x)), rel=1e-3)
    assert stats.newey_west_se(x) == pytest.approx(x.std() / np.sqrt(len(x)), rel=0.1)


def test_hac_wider_for_autocorrelated_series():
    rng = np.random.default_rng(1)
    e = rng.standard_normal(3000)
    x = np.zeros_like(e)
    for i in range(1, len(x)):
        x[i] = 0.7 * x[i - 1] + e[i]
    assert stats.newey_west_se(x) > 1.5 * x.std() / np.sqrt(len(x))


def test_holm():
    adj = stats.holm([0.01, 0.04, 0.03])
    np.testing.assert_allclose(adj, [0.03, 0.06, 0.06])


def test_bootstrap_ci_covers_mean():
    x = np.random.default_rng(2).normal(1.0, 1.0, 400)
    lo, hi = stats.bootstrap_ci(x, B=300)
    assert lo < 1.0 < hi


def test_calibration_recovers_volatility():
    df = synthetic_lobster(daily_vol=0.02, spread_ticks=2, seed=4)
    est = estimate_params(df)
    assert est["daily_vol"] == pytest.approx(0.02, rel=0.25)
    assert est["spread_ticks"] == pytest.approx(2.0, rel=0.05)
    assert to_regime(est).name == "calibrated"


def test_config_yaml_override(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("task:\n  n_steps: 12\ntrain:\n  iterations: 3\n")
    c = Config.load(str(p))
    assert c.task.n_steps == 12 and c.train.iterations == 3
    p.write_text("task:\n  bogus: 1\n")
    with pytest.raises(KeyError):
        Config.load(str(p))
