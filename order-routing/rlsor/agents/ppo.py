"""Recurrent Proximal Policy Optimization for smart order routing (objective 2).

Episodes have a fixed maximum length, so each iteration collects a batch of
complete parent orders and back-propagates through whole sequences. Additions to
vanilla PPO, motivated by the robustness goals of the proposal:

* domain randomization of market parameters (done by the scenario sampler);
* a policy-smoothness regulariser, KL(pi(o) || pi(o + noise)), that penalises
  policies whose decisions flip under small perturbations of the market state
  and therefore tend not to transfer across regimes;
* an exogenous-noise control variate on the reward (simulation-only, unbiased);
* model selection on a chronologically later validation period.
"""
from __future__ import annotations

import copy
import time
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from rlsor.agents.baselines import Strategy
from rlsor.agents.networks import ActorCritic
from rlsor.config import Config
from rlsor.env.execution_env import ExecutionEnv


class PPOTrainer:
    def __init__(self, cfg: Config, envs: List[ExecutionEnv], recurrent: bool = True,
                 use_noise_cv: bool = True, smooth_coef: Optional[float] = None,
                 log: Callable[[str], None] = print):
        self.cfg, self.tc = cfg, cfg.train
        self.envs = envs
        self.T = cfg.task.n_steps
        torch.manual_seed(self.tc.seed)
        np.random.seed(self.tc.seed)
        e0 = envs[0]
        self.net = ActorCritic(e0.obs_dim, e0.action_dims, self.tc.hidden, recurrent)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=self.tc.lr, eps=1e-5)
        self.use_noise_cv = use_noise_cv
        self.smooth_coef = self.tc.smooth_coef if smooth_coef is None else smooth_coef
        self.log = log
        self.history: List[Dict] = []

    # ------------------------------------------------------------------
    @torch.no_grad()
    def collect(self):
        E, T, D = len(self.envs), self.T, self.envs[0].obs_dim
        obs = np.zeros((E, T, D), np.float32)
        acts = np.zeros((E, T, 3), np.int64)
        logp = np.zeros((E, T), np.float32)
        vals = np.zeros((E, T), np.float32)
        rews = np.zeros((E, T), np.float32)
        mask = np.zeros((E, T), np.float32)
        raw_is = np.zeros(E)
        cur = np.stack([env.reset() for env in self.envs])
        alive = np.ones(E, bool)
        h = self.net.initial_state(E)
        for t in range(T):
            logits, v, h = self.net(torch.from_numpy(cur).unsqueeze(1), h)
            dists = self.net.dists([l[:, 0] for l in logits])
            a = torch.stack([d.sample() for d in dists], -1)
            lp = sum(d.log_prob(a[:, i]) for i, d in enumerate(dists))
            obs[:, t], acts[:, t], logp[:, t], vals[:, t] = cur, a.numpy(), lp.numpy(), v[:, 0].numpy()
            mask[:, t] = alive
            nxt = cur.copy()
            for i, env in enumerate(self.envs):
                if not alive[i]:
                    continue
                o, r, done, info = env.step(acts[i, t])
                raw_is[i] -= r
                rews[i, t] = r + (info["noise_cv"] if self.use_noise_cv else 0.0)
                nxt[i] = o
                if done:
                    alive[i] = False
            cur = nxt
            if not alive.any():
                break
        return dict(obs=obs, acts=acts, logp=logp, vals=vals, rews=rews, mask=mask, raw_is=raw_is)

    def advantages(self, b):
        r = b["rews"] * self.tc.reward_scale
        v, m = b["vals"], b["mask"]
        E, T = r.shape
        adv = np.zeros_like(r)
        last = np.zeros(E, np.float32)
        for t in reversed(range(T)):
            nv = v[:, t + 1] * m[:, t + 1] if t + 1 < T else np.zeros(E, np.float32)
            delta = r[:, t] + self.tc.gamma * nv - v[:, t]
            last = delta + self.tc.gamma * self.tc.gae_lambda * last * (m[:, t + 1] if t + 1 < T else 0)
            adv[:, t] = last * m[:, t]
        return adv, adv + v

    def update(self, b, entropy_coef: float):
        adv, ret = self.advantages(b)
        m = b["mask"].copy()
        # The final step is forced to sweep, so its action carries no information.
        lengths = m.sum(1).astype(int)
        pm = m.copy()
        for i, L in enumerate(lengths):
            if L == self.T:
                pm[i, L - 1] = 0.0
        valid = pm > 0
        adv_n = (adv - adv[valid].mean()) / (adv[valid].std() + 1e-8)
        t = lambda x: torch.from_numpy(np.asarray(x))  # noqa: E731
        obs, acts, old_lp = t(b["obs"]), t(b["acts"]), t(b["logp"])
        adv_t, ret_t, m_t, pm_t = t(adv_n).float(), t(ret).float(), t(m), t(pm)
        old_v = t(b["vals"])
        E = obs.shape[0]
        stats = []
        for _ in range(self.tc.epochs):
            perm = np.random.permutation(E)
            for s in range(0, E, self.tc.minibatch_episodes):
                idx = perm[s:s + self.tc.minibatch_episodes]
                logits, v, _ = self.net(obs[idx])
                dists = self.net.dists(logits)
                lp = sum(d.log_prob(acts[idx][..., i]) for i, d in enumerate(dists))
                ent = sum(d.entropy() for d in dists)
                ratio = torch.exp(lp - old_lp[idx])
                a = adv_t[idx]
                pg = -torch.min(ratio * a, torch.clamp(ratio, 1 - self.tc.clip, 1 + self.tc.clip) * a)
                pmask, vmask = pm_t[idx], m_t[idx]
                pg_loss = (pg * pmask).sum() / pmask.sum().clamp(min=1)
                ent_loss = (ent * pmask).sum() / pmask.sum().clamp(min=1)
                v_clip = old_v[idx] + torch.clamp(v - old_v[idx], -1.0, 1.0)
                vl = torch.max((v - ret_t[idx]) ** 2, (v_clip - ret_t[idx]) ** 2)
                v_loss = 0.5 * (vl * vmask).sum() / vmask.sum().clamp(min=1)
                loss = pg_loss + self.tc.value_coef * v_loss - entropy_coef * ent_loss
                smooth = torch.tensor(0.0)
                if self.smooth_coef > 0:
                    noisy = obs[idx] + self.tc.smooth_noise * torch.randn_like(obs[idx])
                    logits_n, _, _ = self.net(noisy)
                    for l, ln in zip(logits, logits_n):
                        kl = (F.softmax(l.detach(), -1) * (F.log_softmax(l.detach(), -1)
                                                          - F.log_softmax(ln, -1))).sum(-1)
                        smooth = smooth + (kl * pmask).sum() / pmask.sum().clamp(min=1)
                    loss = loss + self.smooth_coef * smooth
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.tc.max_grad_norm)
                self.opt.step()
                with torch.no_grad():
                    kl_old = ((ratio - 1) - torch.log(ratio)) * pmask
                stats.append([pg_loss.item(), v_loss.item(), ent_loss.item(), smooth.item(),
                              (kl_old.sum() / pmask.sum()).item()])
        return np.mean(stats, 0)

    # ------------------------------------------------------------------
    def train(self, validate: Optional[Callable[["PPOTrainer"], float]] = None,
              iterations: Optional[int] = None) -> ActorCritic:
        iters = iterations or self.tc.iterations
        best_score, best_state = np.inf, copy.deepcopy(self.net.state_dict())
        t0 = time.time()
        for it in range(1, iters + 1):
            frac = (it - 1) / max(1, iters - 1)
            ent = self.tc.entropy_coef + frac * (self.tc.entropy_final - self.tc.entropy_coef)
            for g in self.opt.param_groups:
                g["lr"] = self.tc.lr * (1 - 0.9 * frac)
            batch = self.collect()
            pg, vl, en, sm, kl = self.update(batch, ent)
            rec = {"iter": it, "train_is_bps": float(batch["raw_is"].mean()),
                   "entropy": float(en), "approx_kl": float(kl), "value_loss": float(vl),
                   "smooth_kl": float(sm), "time": time.time() - t0}
            if validate is not None and (it % self.tc.eval_every == 0 or it == iters):
                score = validate(self)
                rec["val_is_bps"] = score
                if score < best_score:
                    best_score, best_state = score, copy.deepcopy(self.net.state_dict())
                self.log(f"iter {it:4d}  train IS {rec['train_is_bps']:7.2f} bps  "
                         f"val IS {score:7.2f} bps  ent {en:5.2f}  kl {kl:.4f}  "
                         f"[{rec['time']:.0f}s]")
            self.history.append(rec)
        if validate is not None:
            self.net.load_state_dict(best_state)
            self.best_val = best_score
        return self.net


class RLPolicy(Strategy):
    """Wraps a trained ActorCritic as a Strategy (greedy or sampled actions).

    `override` fixes chosen action heads to a baseline choice; it is used for the
    cost attribution of research question 6 (e.g. forbid venue selection).
    """

    def __init__(self, net: ActorCritic, name: str = "PPO-SOR", greedy: bool = True,
                 override: Optional[Callable] = None, seed: int = 0):
        self.net = net.eval()
        self.name = name
        self.greedy = greedy
        self.override = override
        self.gen = torch.Generator().manual_seed(seed)

    def reset(self, env):
        self.h = self.net.initial_state(1)

    @torch.no_grad()
    def act(self, env, obs):
        logits, _, self.h = self.net(torch.from_numpy(obs).view(1, 1, -1), self.h)
        if self.greedy:
            a = [int(l[0, 0].argmax()) for l in logits]
        else:
            a = [int(torch.multinomial(torch.softmax(l[0, 0], -1), 1, generator=self.gen))
                 for l in logits]
        if self.override is not None:
            a = self.override(env, obs, a)
        return env.decode(a)


def save_policy(net: ActorCritic, cfg: Config, path: str, extra: Optional[dict] = None):
    torch.save({"state_dict": net.state_dict(), "config": cfg.to_dict(),
                "recurrent": net.recurrent, "hidden": net.hidden,
                "action_dims": net.action_dims, "extra": extra or {}}, path)


def load_policy(path: str, obs_dim: int) -> ActorCritic:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = ActorCritic(obs_dim, ck["action_dims"], ck["hidden"], ck["recurrent"])
    net.load_state_dict(ck["state_dict"])
    return net.eval()
