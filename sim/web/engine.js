/* Offline ETF simulator engine: a line-for-line JavaScript mirror of sim/engine.py, sim/costs.py,
   sim/benchmarks.py and the Risk Agent and Coordinator in sim/agents.py. Prediction scores and regime
   probabilities come precomputed in the data bundle (they are fitted on training and validation weeks
   only and do not depend on any setting here). Checked against Python by sim/web/parity.cjs. */
(function (root) {
  "use strict";
  const WPY = 52;
  const DEFAULTS = {
    strategy: "agents", tilt: 0.25, useRisk: true, brake: true, vol: true, cvar: true,
    max_weight: 0.35, dd_brake: 0.15, dd_release: 0.075, brake_exposure: 0.5,
    vol_cap: 0.12, cov_window: 104, cvar_cap: 0.05, cvar_window: 156, band: 0.0075,
    cost_mult: 1, account_usd: 10000,
  };
  const BENCH = {
    buy_hold_spy: "Buy & hold SPY", equal_weight_hold: "Equal weight, buy & hold",
    equal_weight_qtr: "Equal weight, quarterly rebalance", sixty_forty_qtr: "60/40 SPY/IEF, quarterly",
    sma40_trend: "40-week moving-average trend", inverse_vol_monthly: "Inverse volatility, monthly",
  };

  const sum = a => { let s = 0; for (const v of a) s += v; return s; };
  const mean = a => sum(a) / a.length;
  const std1 = a => { const m = mean(a); let s = 0; for (const v of a) s += (v - m) * (v - m); return Math.sqrt(s / (a.length - 1)); };
  const std0 = a => { const m = mean(a); let s = 0; for (const v of a) s += (v - m) * (v - m); return Math.sqrt(s / a.length); };

  function create(B) {
    const T = B.dates.length, N = B.assets.length;
    const O = B.O, C = B.C, DV = B.DV, rf = B.rf, S = B.score;
    // R[j][i]: return of week j+1 (Python R = C[1:] / C[:-1] - 1)
    const R = [];
    for (let j = 0; j < T - 1; j++) R.push(C[j + 1].map((v, i) => v / C[j][i] - 1));
    const col = (rows, i) => rows.map(r => r[i]);
    // 13-week volatility for the cost model (sim/costs.py weekly_vol)
    const vol13 = Array.from({ length: T }, (_, t) => t >= 14
      ? Array.from({ length: N }, (_, i) => std1(col(R.slice(t - 13, t), i))) : null);
    const spy = B.assets.indexOf("SPY"), ief = B.assets.indexOf("IEF");

    function unitCost(t, trade, valueUsd) {
      return trade.map((d, i) => {
        const v = vol13[t] ? vol13[t][i] : 0.02;
        const impact = 0.1 * v * Math.sqrt(Math.abs(d) * valueUsd / Math.max(DV[t][i], 1));
        return 0.5e-4 + 0.00865 * v + impact;
      });
    }

    // sim/engine.py run(), trades sized in dollars at the decision close and filled at the next open
    function run(decide, t0, t1, p) {
      let w = new Array(N).fill(0);
      const equity = [1], out = { ret: [], turnover: [], cost: [], w: [], trade: [], hold: [], vopen: [], rf: rf.slice(t0, t1) };
      for (let t = t0; t < t1; t++) {
        const target = decide(t, { w, equity });
        const O1 = O[t + 1], C0 = C[t], C1 = C[t + 1], r_f = rf[t];
        const cash = 1 - sum(w);
        const atOpen = w.map((x, i) => x * O1[i] / C0[i]);
        const vOpen = cash + sum(atOpen);
        const wOpen = atOpen.map(x => x / vOpen);
        let wNew, trade;
        if (target == null) { wNew = wOpen; trade = new Array(N).fill(0); }
        else { wNew = target.map((x, i) => (atOpen[i] + (x - w[i])) / vOpen); trade = wNew.map((x, i) => x - wOpen[i]); }
        const unit = unitCost(t, trade, p.account_usd * equity[equity.length - 1] * vOpen).map(u => u * p.cost_mult);
        let c = 0; for (let i = 0; i < N; i++) c += Math.abs(trade[i]) * unit[i];
        const cashNew = 1 - sum(wNew);
        let growth = 0; for (let i = 0; i < N; i++) growth += wNew[i] * C1[i] / O1[i];
        const r = vOpen * (growth + cashNew * (1 + r_f) - c) - 1;
        const hold = wNew.map((x, i) => x * C1[i] / O1[i] * vOpen);
        w = hold.map(x => x / (1 + r));
        equity.push(equity[equity.length - 1] * (1 + r));
        out.ret.push(r); out.turnover.push(0.5 * sum(trade.map(Math.abs))); out.cost.push(c * vOpen);
        out.w.push(wNew); out.trade.push(trade); out.hold.push(w.slice()); out.vopen.push(vOpen);
      }
      out.equity = equity; out.state = { w, equity };
      return out;
    }

    // sim/agents.py Coordinator: proposal -> Risk Agent -> no-trade band
    function coordinator(p, t0) {
      let braked = false;
      const log = [];
      function propose(t) {
        if (p.tilt > 0) {
          const s = S[t], m = mean(s), sd = std0(s);
          const w = s.map(v => Math.max(0, 1 + p.tilt * (v - m) / (sd + 1e-9)));
          const tot = sum(w);
          return w.map(v => v / tot);
        }
        return new Array(N).fill(1 / N);
      }
      function risk(t, w, equity, fired) {
        w = w.map(v => Math.min(v, p.max_weight));
        const eq = equity[equity.length - 1], dd = eq / Math.max(...equity) - 1;
        if (p.brake) {
          if (braked && dd > -p.dd_release) braked = false;
          if (!braked && dd < -p.dd_brake) braked = true;
          if (braked) { w = w.map(v => v * p.brake_exposure); fired.push("drawdown_brake"); }
        }
        if (p.vol) {
          const X = R.slice(Math.max(0, t - p.cov_window), t);
          const pr = X.map(row => { let s = 0; for (let i = 0; i < N; i++) s += row[i] * w[i]; return s; });
          const vol = Math.sqrt(std1(pr) ** 2 * WPY);
          if (vol > p.vol_cap) { w = w.map(v => v * p.vol_cap / vol); fired.push("vol_cap"); }
        }
        if (p.cvar) {
          const X = R.slice(Math.max(0, t - p.cvar_window), t);
          const pr = X.map(row => { let s = 0; for (let i = 0; i < N; i++) s += row[i] * w[i]; return s; }).sort((a, b) => a - b);
          const k = Math.max(1, Math.ceil(0.05 * pr.length));
          const cvar = -mean(pr.slice(0, k));
          if (cvar > p.cvar_cap) { w = w.map(v => v * p.cvar_cap / cvar); fired.push("cvar_cap"); }
        }
        return w;
      }
      function decide(t, s, first) {
        let w = propose(t);
        const fired = [];
        if (p.useRisk) w = risk(t, w, s.equity, fired);
        let move = 0; for (let i = 0; i < N; i++) move = Math.max(move, Math.abs(w[i] - s.w[i]));
        const traded = (first === undefined ? t === t0 : first) || move >= p.band;
        log.push({ t, triggers: fired, exposure: sum(w), traded, target: w, braked });
        return traded ? w : null;
      }
      return { decide, log };
    }

    function benchmark(key, t0) {
      const ew = new Array(N).fill(1 / N), eye = i => Array.from({ length: N }, (_, j) => j === i ? 1 : 0);
      const w64 = eye(spy).map((v, i) => 0.6 * v + (i === ief ? 0.4 : 0));
      switch (key) {
        case "buy_hold_spy": return t => t === t0 ? eye(spy) : null;
        case "equal_weight_hold": return t => t === t0 ? ew : null;
        case "equal_weight_qtr": return t => (t - t0) % 13 === 0 ? ew : null;
        case "sixty_forty_qtr": return t => (t - t0) % 13 === 0 ? w64 : null;
        case "sma40_trend": return t => C[t].map((v, i) => {
          let s = 0; for (let k = t - 39; k <= t; k++) s += C[k][i];
          return v > s / 40 ? 1 / N : 0;
        });
        case "inverse_vol_monthly": return t => {
          if ((t - t0) % 4) return null;
          const inv = Array.from({ length: N }, (_, i) => 1 / std1(col(R.slice(t - 13, t), i)));
          const tot = sum(inv); return inv.map(v => v / tot);
        };
      }
      throw new Error("unknown strategy " + key);
    }

    // Run one strategy over [t0, t1). For the agents, also make the decision after the last close.
    function simulate(p, t0, t1) {
      p = Object.assign({}, DEFAULTS, p);
      if (p.strategy === "agents") {
        const c = coordinator(p, t0);
        const res = run((t, s) => c.decide(t, s), t0, t1, p);
        res.log = c.log.slice();
        const next = c.decide(t1, res.state, false);
        res.next = { target: c.log[c.log.length - 1].target, triggers: c.log[c.log.length - 1].triggers, traded: next != null };
        return res;
      }
      return run(benchmark(p.strategy, t0), t0, t1, p);
    }

    return { T, N, R, run, simulate, coordinator, benchmark };
  }

  // sim/engine.py summary()
  function metrics(ret, rf, turnover, cost) {
    const n = ret.length, ex = ret.map((r, i) => r - rf[i]);
    const curve = [1]; for (const r of ret) curve.push(curve[curve.length - 1] * (1 + r));
    let peak = 1, mdd = 0; for (const v of curve) { peak = Math.max(peak, v); mdd = Math.min(mdd, v / peak - 1); }
    const cagr = curve[n] ** (WPY / n) - 1, a = Math.sqrt(WPY);
    const down = Math.sqrt(mean(ex.map(v => Math.min(v, 0) ** 2)));
    return {
      weeks: n, cum_return: curve[n] - 1, cagr, vol: std1(ret) * a, sharpe: mean(ex) / std1(ex) * a,
      sortino: mean(ex) / down * a, max_dd: mdd, calmar: cagr / Math.abs(mdd), worst_week: Math.min(...ret),
      hit_rate: ret.filter(r => r > 0).length / n,
      turnover_pa: turnover ? mean(turnover) * WPY : null, cost_bps_pa: cost ? mean(cost) * WPY * 1e4 : null,
    };
  }

  const api = { create, metrics, DEFAULTS, BENCH };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.SimEngine = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
