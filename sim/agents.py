"""Rule-based agents of the multi-agent pipeline, rebuilt from the README and the committed results.

Regime Agent      3-state Gaussian HMM on market return and volatility, fitted on training weeks only,
                  forward-filtered (no smoothing, so no look-ahead).
Prediction Agent  ridge regression of the cross-sectionally standardised forward 4-week return on
                  per-asset features; penalty chosen by validation rank IC.
Risk Agent        hard limits independent of any reward: position cap, drawdown brake, volatility cap,
                  tail-loss (CVaR) cap. Settings fitted to the committed agents-only results.
Coordinator       proposal -> risk -> no-trade band -> order, with an audit trail of every trigger.

The trained PPO policy is NOT run here: its 27 inputs per asset came from feature code that was never
committed, so the saved weights cannot be fed correctly.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from .data import Panel

# ----------------------------------------------------------------------------- regime


class RegimeAgent:
    STATES = ["calm", "normal", "stress"]

    def __init__(self, p: Panel, fit_span: tuple[int, int], vol_window: int = 13):
        spy = p.assets.index("SPY")
        r = np.r_[np.nan, p.C[1:, spy] / p.C[:-1, spy] - 1]
        lv = np.full(p.T, np.nan)
        for t in range(vol_window, p.T):
            lv[t] = np.log(r[t - vol_window + 1: t + 1].std(ddof=1) + 1e-6)
        raw = np.column_stack([r, lv])
        a, b = fit_span
        self.mu_x, self.sd_x = np.nanmean(raw[a:b], 0), np.nanstd(raw[a:b], 0)
        self.X = (raw - self.mu_x) / self.sd_x
        self._fit(self.X[a:b])
        self.prob = self._filter(self.X)

    def _fit(self, X: np.ndarray, iters: int = 200) -> None:
        K, (n, d) = 3, X.shape
        q = np.quantile(X[:, 1], [0, 1 / 3, 2 / 3, 1])
        lab = np.clip(np.searchsorted(q, X[:, 1]) - 1, 0, 2)
        mu = np.array([X[lab == k].mean(0) for k in range(K)])
        cov = np.array([np.cov(X[lab == k].T) + 1e-3 * np.eye(d) for k in range(K)])
        A = np.full((K, K), 0.05) + np.eye(K) * 0.85
        pi = np.full(K, 1 / K)
        for _ in range(iters):
            B = np.column_stack([self._pdf(X, mu[k], cov[k]) for k in range(K)])
            al, c = np.zeros((n, K)), np.zeros(n)
            al[0] = pi * B[0]; c[0] = al[0].sum(); al[0] /= c[0]
            for t in range(1, n):
                al[t] = (al[t - 1] @ A) * B[t]; c[t] = al[t].sum(); al[t] /= c[t]
            be = np.ones((n, K))
            for t in range(n - 2, -1, -1):
                be[t] = (A @ (B[t + 1] * be[t + 1])) / c[t + 1]
            g = al * be
            xi = np.zeros((K, K))
            for t in range(n - 1):
                x = al[t][:, None] * A * (B[t + 1] * be[t + 1])[None] / c[t + 1]
                xi += x
            pi = g[0]
            A = xi / xi.sum(1, keepdims=True)
            for k in range(K):
                w = g[:, k] / g[:, k].sum()
                mu[k] = w @ X
                D = X - mu[k]
                cov[k] = (w[:, None] * D).T @ D + 1e-4 * np.eye(d)
        order = np.argsort(mu[:, 1])                     # calm -> stress by volatility
        self.mu, self.cov = mu[order], cov[order]
        self.A, self.pi = A[np.ix_(order, order)], pi[order]

    @staticmethod
    def _pdf(X, m, S):
        D = X - m
        inv, det = np.linalg.inv(S), np.linalg.det(S)
        return np.exp(-0.5 * np.einsum("ij,jk,ik->i", D, inv, D)) / (2 * np.pi * np.sqrt(det)) + 1e-300

    def _filter(self, X: np.ndarray) -> np.ndarray:
        P = np.full((len(X), 3), np.nan)
        a = self.pi.copy()
        for t, x in enumerate(X):
            if np.isnan(x).any():
                continue
            b = np.array([self._pdf(x[None], self.mu[k], self.cov[k])[0] for k in range(3)])
            a = (a @ self.A) * b
            a /= a.sum()
            P[t] = a
        return P


# ----------------------------------------------------------------------------- prediction

FEATURES = ["mom_1w", "mom_4w", "mom_13w", "mom_26w", "mom_52w", "vol_13w", "vol_52w",
            "dist_sma40", "range_1w", "dvol_chg_4w"]


class PredictionAgent:
    HORIZON = 4

    def __init__(self, p: Panel, idx: list[int], splits: dict):
        self.p, self.idx = p, idx
        self.F = self._features()
        self.Y = self._target()
        (a, b), (_, c), (_, d) = splits["train"], splits["val"], splits["test"]
        h = self.HORIZON
        tr = np.arange(a, b - h)                         # targets known before the training period ends
        va, te = np.arange(b, c - h), np.arange(c, d - h)
        grid = (1.0, 10.0, 100.0, 1000.0, 10000.0)
        fits = {al: self._ridge(tr, al) for al in grid}
        val_ic = {al: self.rank_ic(fits[al], va) for al in grid}
        self.alpha = max(val_ic, key=val_ic.get)
        self.coef = fits[self.alpha]
        self.diagnostics = {
            "alpha_grid_val_ic": {str(k): round(v, 4) for k, v in val_ic.items()}, "alpha": self.alpha,
            "rank_ic_train_in_sample": round(self.rank_ic(self.coef, tr), 4),
            "rank_ic_train_out_of_fold": round(self._oof_ic(tr), 4),
            "rank_ic_val": round(self.rank_ic(self.coef, va), 4),
            "rank_ic_test": round(self.rank_ic(self.coef, te), 4),
            "target": "forward 4-week return, cross-sectionally standardised", "features": FEATURES}

    def _features(self) -> np.ndarray:
        p, i = self.p, self.idx
        C = p.C[:, i]
        r = np.vstack([np.full((1, len(i)), np.nan), C[1:] / C[:-1] - 1])
        T = p.T
        F = np.full((T, len(i), len(FEATURES)), np.nan)
        for t in range(53, T):
            F[t, :, 0] = r[t]
            for j, k in ((1, 4), (2, 13), (3, 26), (4, 52)):
                F[t, :, j] = C[t] / C[t - k] - 1
            F[t, :, 5] = r[t - 12: t + 1].std(0, ddof=1)
            F[t, :, 6] = r[t - 51: t + 1].std(0, ddof=1)
            F[t, :, 7] = C[t] / C[t - 39: t + 1].mean(0) - 1
            F[t, :, 8] = (p.H[t, i] - p.L[t, i]) / C[t]
            F[t, :, 9] = np.log(p.DV[t - 3: t + 1, i].mean(0) / p.DV[t - 7: t - 3, i].mean(0))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)          # warm-up rows are all NaN
            mu, sd = np.nanmean(F, 1, keepdims=True), np.nanstd(F, 1, keepdims=True)
        return np.nan_to_num((F - mu) / np.where(sd > 0, sd, 1.0))          # standardised across assets

    def _target(self) -> np.ndarray:
        C, h = self.p.C[:, self.idx], self.HORIZON
        Y = np.full(C.shape, np.nan)
        Y[:-h] = C[h:] / C[:-h] - 1
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)          # last h rows have no target yet
            return (Y - np.nanmean(Y, 1, keepdims=True)) / np.nanstd(Y, 1, keepdims=True)

    def _ridge(self, ts, alpha):
        X = self.F[ts].reshape(-1, len(FEATURES)); y = self.Y[ts].reshape(-1)
        return np.linalg.solve(X.T @ X + alpha * np.eye(X.shape[1]), X.T @ y)

    def score(self, t: int, coef=None) -> np.ndarray:
        return self.F[t] @ (self.coef if coef is None else coef)

    def rank_ic(self, coef, ts) -> float:
        rk = lambda v: np.argsort(np.argsort(v))
        return float(np.mean([np.corrcoef(rk(self.F[t] @ coef), rk(self.Y[t]))[0, 1] for t in ts]))

    def _oof_ic(self, ts, folds: int = 5) -> float:
        parts = np.array_split(ts, folds)
        out = []
        for k in range(folds):
            fit = np.concatenate([parts[j] for j in range(folds) if j != k])
            out.append(self.rank_ic(self._ridge(fit, self.alpha), parts[k]))
        return float(np.mean(out))


# ----------------------------------------------------------------------------- risk and coordination


@dataclass
class RiskLimits:
    max_weight: float = 0.35
    dd_brake: float = 0.15            # engage when drawdown exceeds 15% ...
    dd_release: float = 0.075         # ... release when it recovers to 7.5%
    brake_exposure: float = 0.5
    vol_cap: float = 0.12             # ex-ante annualised volatility, 104-week covariance
    cov_window: int = 104
    cvar_cap: float = 0.05            # 95% historical CVaR of weekly return, 156-week window
    cvar_window: int = 156
    band: float = 0.0075              # skip orders when no weight moves more than this


@dataclass
class Coordinator:
    p: Panel
    idx: list[int]
    t0: int
    limits: RiskLimits = field(default_factory=RiskLimits)
    use_risk: bool = True
    tilt: float = 0.0                 # 0 = equal-weight proposal; >0 = tilt by Prediction Agent scores
    predictor: PredictionAgent | None = None
    regime: RegimeAgent | None = None

    def __post_init__(self):
        self.R = self.p.C[1:] / self.p.C[:-1] - 1
        self.braked = False
        self.log: list[dict] = []

    def propose(self, t: int) -> np.ndarray:
        n = len(self.idx)
        if self.tilt and self.predictor is not None:
            z = self.predictor.score(t)
            z = (z - z.mean()) / (z.std() + 1e-9)
            w = np.maximum(0.0, 1 + self.tilt * z)
            w = w / w.sum()
        else:
            w = np.full(n, 1 / n)
        return w

    def risk(self, t: int, w: np.ndarray, equity: list[float]) -> tuple[np.ndarray, list[str]]:
        L, fired = self.limits, []
        w = np.minimum(w, L.max_weight)
        eq = np.asarray(equity)
        dd = eq[-1] / eq.max() - 1
        if self.braked and dd > -L.dd_release:
            self.braked = False
        if not self.braked and dd < -L.dd_brake:
            self.braked = True
        if self.braked:
            w = w * L.brake_exposure; fired.append("drawdown_brake")
        X = self.R[max(0, t - L.cov_window): t][:, self.idx]
        vol = float(np.sqrt(w @ np.cov(X.T) @ w * 52))
        if vol > L.vol_cap:
            w = w * L.vol_cap / vol; fired.append("vol_cap")
        pr = self.R[max(0, t - L.cvar_window): t][:, self.idx] @ w
        k = max(1, int(np.ceil(0.05 * len(pr))))
        cvar = float(-np.sort(pr)[:k].mean())
        if cvar > L.cvar_cap:
            w = w * L.cvar_cap / cvar; fired.append("cvar_cap")
        return w, fired

    def __call__(self, t: int, s) -> np.ndarray | None:
        if t == self.t0:
            self.braked, self.log = False, []
        w = self.propose(t)
        fired: list[str] = []
        if self.use_risk:
            w, fired = self.risk(t, w, s.equity)
        trade = t == self.t0 or np.abs(w - s.w).max() >= self.limits.band
        reg = None if self.regime is None else self.regime.STATES[int(np.nanargmax(self.regime.prob[t]))]
        self.log.append({"date": str(self.p.dates[t].date()), "regime": reg, "triggers": fired,
                         "exposure": round(float(w.sum()), 4), "traded": bool(trade)})
        return w if trade else None
