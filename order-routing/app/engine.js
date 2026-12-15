/* Order-routing engine for the browser: a line-for-line JavaScript port of
 * rlsor/market/simulator.py, rlsor/env/execution_env.py, the benchmark
 * strategies and the trained PPO network's forward pass.
 * No network access and no dependencies. Works in a browser (window.SOR) and
 * in Node (module.exports) for the Python-vs-JavaScript parity test.
 */
(function (root) {
  'use strict';

  // ---------------------------------------------------------------- config
  const VENUES = [
    { name: 'NYSE', kind: 'lit', maker_fee: -0.0020, taker_fee: 0.0030, latency_ms: 1.2, volume_share: 0.35, depth_share: 0.40 },
    { name: 'NASDAQ', kind: 'lit', maker_fee: -0.0029, taker_fee: 0.0030, latency_ms: 1.0, volume_share: 0.42, depth_share: 0.45 },
    { name: 'CBOE', kind: 'lit', maker_fee: 0.0018, taker_fee: -0.0005, latency_ms: 1.6, volume_share: 0.23, depth_share: 0.15 },
    { name: 'DARK_A', kind: 'dark', maker_fee: 0.0010, taker_fee: 0.0010, latency_ms: 2.0, volume_share: 0.60, fill_prob: 0.60, informed_prob: 0.35 },
    { name: 'DARK_B', kind: 'dark', maker_fee: 0.0015, taker_fee: 0.0015, latency_ms: 3.0, volume_share: 0.40, fill_prob: 0.25, informed_prob: 0.08 },
  ];
  const RF = ['daily_vol', 'spread_ticks', 'depth_frac', 'volume_mult', 'hawkes_branching', 'imbalance_persistence',
    'imbalance_signal', 'jump_prob', 'jump_size', 'dark_fill_mult', 'informed_mult', 'resilience', 'fade_mult'];
  const RAW = {
    calm: [0.009, 1.2, 0.14, 0.85, 0.20, 0.85, 0.30, 0.002, 3.0, 1.10, 0.80, 0.55, 0.8],
    normal: [0.014, 1.5, 0.11, 1.00, 0.35, 0.80, 0.27, 0.005, 3.0, 1.00, 1.00, 0.45, 1.0],
    volatile: [0.024, 2.2, 0.08, 1.35, 0.50, 0.75, 0.22, 0.010, 3.5, 0.85, 1.25, 0.35, 1.4],
    stressed: [0.045, 4.0, 0.05, 1.90, 0.65, 0.70, 0.18, 0.025, 4.0, 0.60, 1.60, 0.22, 2.0],
    meme: [0.060, 3.0, 0.06, 3.00, 0.75, 0.65, 0.15, 0.030, 4.5, 0.70, 1.80, 0.25, 2.2],
    flash: [0.080, 6.0, 0.03, 2.50, 0.85, 0.60, 0.10, 0.050, 5.0, 0.40, 2.20, 0.12, 3.0],
  };
  const REGIMES = {};
  for (const k in RAW) { const o = { name: k }; RF.forEach((f, i) => { o[f] = RAW[k][i]; }); REGIMES[k] = o; }

  const MARKET = {
    price0: 100.0, tick: 0.01, adv: 5e6, session_minutes: 390.0, dark_volume_frac: 0.15, n_levels: 10,
    level_depth_growth: 0.30, impact_feedback: true, perm_eta: 0.35, transient_gamma: 0.60, transient_decay: 0.55,
    passive_impact_weight: 0.4, dark_impact_weight: 0.2, strategic_strength: 0.8, detection_threshold: 0.15,
    detection_memory: 0.7, fade_rate_per_ms: 0.08, fade_depth_frac: 0.5, cross_venue_fade_per_ms: 0.12,
    informed_move: 0.8, regime_switch_prob: 0.01,
  };
  const TASK = {
    n_steps: 30, pct_adv_range: [0.01, 0.20], horizon_range: [5.0, 240.0], max_participation: 0.35,
    size_multipliers: [0.0, 0.5, 1.0, 1.5, 2.0, 3.0], unfilled_penalty_bps: 100.0,
  };
  const PASSIVE = 0, AGGRESSIVE = 1, SPLIT_LIT = -1;
  const SWITCH_ORDER = ['calm', 'normal', 'volatile', 'stressed'];
  const N_EXO = 12, OBS_DIM = 26;

  // ------------------------------------------------------------ randomness
  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function makeRng(seed) {
    const u = mulberry32(seed >>> 0);
    let spare = null;
    return {
      random: u,
      normal() {
        if (spare !== null) { const s = spare; spare = null; return s; }
        let a = 0; while (a === 0) a = u();
        const b = u(), r = Math.sqrt(-2 * Math.log(a));
        spare = r * Math.sin(2 * Math.PI * b);
        return r * Math.cos(2 * Math.PI * b);
      },
      int(n) { return Math.floor(u() * n); },
    };
  }

  const tanh = Math.tanh, exp = Math.exp, sqrt = Math.sqrt, log = Math.log;
  const clip = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
  function intradayProfile(f) { const x = 2 * f - 1; return (1 + 1.6 * x * x) / (1 + 1.6 / 3); }
  function expectedVolume(start, horizon, session, adv, vm) {
    let s = 0; for (let k = 0; k < 64; k++) s += intradayProfile(start + (k + 0.5) / 64 * horizon / session);
    return adv * horizon / session * (s / 64) * vm;
  }

  // ------------------------------------------------------------- simulator
  class Simulator {
    constructor(cfg, sc, nSteps) {
      this.cfg = cfg; this.sc = sc; this.side = sc.side; this.nSteps = nSteps;
      this.lit = VENUES.filter(v => v.kind === 'lit'); this.dark = VENUES.filter(v => v.kind === 'dark');
      this.nLit = this.lit.length; this.nDark = this.dark.length;
      this.dt = sc.horizon / nSteps; this.regime = sc.regime;
      if (sc.exo && sc.uni) { this.exo = sc.exo; this.uni = sc.uni; } else {
        const r = makeRng(sc.seed), ne = N_EXO + 2 * this.nLit, nu = 4 + this.nLit + 3 * this.nDark;
        this.exo = []; this.uni = [];
        for (let t = 0; t <= nSteps; t++) { const a = []; for (let j = 0; j < ne; j++) a.push(r.normal()); this.exo.push(a); }
        for (let t = 0; t <= nSteps; t++) { const a = []; for (let j = 0; j < nu; j++) a.push(r.random()); this.uni.push(a); }
      }
      const norm = a => { const s = a.reduce((p, q) => p + q, 0); return a.map(x => x / s); };
      this.litVol = norm(this.lit.map(v => v.volume_share));
      this.litDepth = norm(this.lit.map(v => v.depth_share));
      this.darkVol = norm(this.dark.map(v => v.volume_share));
      this.lat = this.lit.map(v => v.latency_ms);
      this.t = 0; this.x = log(cfg.price0); this.J = 0; this.P = 0; this.D = 0; this.A = 0;
      this.I = 0.5 * this.exo[0][1]; this.excite = 1; this.lastMult = 1; this.detector = 0; this.qEff = 0;
      this.depleted = new Array(this.nLit).fill(0); this.vwapNum = 0; this.vwapDen = 0; this.pendingAdverse = 0;
      this.mid0 = this.mid(); this.prepare();
    }
    mid() { return exp(this.x + this.J + this.P + this.D + this.A); }
    stepVol() { return this.regime.daily_vol * sqrt(this.dt / this.cfg.session_minutes); }
    expectedStepVolume(t) {
      if (t === undefined) t = this.t;
      const frac = this.sc.start_frac + (t + 0.5) * this.dt / this.cfg.session_minutes;
      return this.cfg.adv * this.dt / this.cfg.session_minutes * intradayProfile(Math.min(frac, 1)) * this.regime.volume_mult;
    }
    prepare() {
      const r = this.regime, z = this.exo[this.t];
      this.excite = 0.6 * this.excite + 0.4 * this.lastMult;
      let mult = ((1 - r.hawkes_branching) + r.hawkes_branching * this.excite) * exp(0.3 * z[4] - 0.045);
      this.jump = this.uni[this.t][0] < r.jump_prob;
      if (this.jump) mult *= 2;
      this.volMult = mult; this.volume = this.expectedStepVolume() * mult;
      const spread = r.spread_ticks * exp(0.25 * z[5]) * (this.jump ? 2 : 1);
      this.spreadTicks = Math.max(1, roundHalfEven(spread));
      const base = r.depth_frac * this.expectedStepVolume(), tilt = 0.4 * tanh(this.I) * this.side;
      this.takeDepth = []; this.joinDepth = []; this.imbObs = [];
      for (let i = 0; i < this.nLit; i++) {
        const noise = exp(0.3 * z[N_EXO + i] - 0.045);
        const avail = clip(1 - this.depleted[i] / (base * this.litDepth[i] * 4 + 1e-9), 0.2, 1);
        const vb = base * this.litDepth[i] * noise;
        this.takeDepth.push(vb * (1 - tilt) * avail); this.joinDepth.push(vb * (1 + tilt));
        this.imbObs.push(clip(tanh(this.I) + 0.3 * z[N_EXO + this.nLit + i], -1, 1));
      }
    }
    snapshot() {
      const b = this.regime.depth_frac * this.expectedStepVolume();
      return {
        spreadTicks: this.spreadTicks, takeDepth: this.takeDepth.slice(), joinDepth: this.joinDepth.slice(),
        imbalance: this.imbObs.map(v => v * this.side),
        depletion: this.depleted.map((d, i) => d / (b * this.litDepth[i] * 4 + 1e-9)),
      };
    }
    fadeProbs(spray) {
      const r = this.regime, c = this.cfg, mn = Math.min(...this.lat);
      return this.lat.map(l => {
        let h = c.fade_rate_per_ms * l * r.fade_mult;
        if (spray) h += c.cross_venue_fade_per_ms * (l - mn) * r.fade_mult;
        return 1 - exp(-h);
      });
    }
    walk(qty, idx, res, spray) {
      const c = this.cfg, tick = c.tick, side = this.side, s0 = this.mid();
      const touch = s0 + side * this.spreadTicks * tick / 2, fade = this.fadeProbs(spray), depth = {};
      for (const i of idx) { let d = this.takeDepth[i]; if (this.uni[this.t][4 + i] < fade[i]) d *= (1 - c.fade_depth_frac); depth[i] = d; }
      let remaining = qty, filled = 0;
      for (let k = 0; k < c.n_levels; k++) {
        if (remaining <= 1e-9) break;
        const price = touch + side * k * tick, grow = 1 + c.level_depth_growth * k;
        let total = 0; const avail = idx.map(i => { const a = depth[i] * grow; total += a; return a; });
        if (total <= 0) continue;
        const take = Math.min(remaining, total);
        idx.forEach((i, n) => {
          const q = take * avail[n] / total; if (q <= 0) return;
          const v = this.lit[i];
          res.cost_vs_mid += side * (price - s0) * q; res.fees += v.taker_fee * q;
          res.venue_fills[v.name] = (res.venue_fills[v.name] || 0) + q;
          if (c.impact_feedback) this.depleted[i] += q;
        });
        remaining -= take; filled += take;
      }
      res.aggressive += filled; return filled;
    }
    darkEvents() {
      const r = this.regime;
      this.darkPresent = []; this.darkContra = []; this.darkInformedContra = []; this.pendingAdverse = 0;
      this.dark.forEach((v, j) => {
        const u = this.uni[this.t].slice(4 + this.nLit + 3 * j, 4 + this.nLit + 3 * j + 3);
        const pPresent = Math.min(0.95, v.fill_prob * r.dark_fill_mult);
        const contra = this.volume * this.cfg.dark_volume_frac * this.darkVol[j] * (-log(Math.max(u[1], 1e-12)));
        const informed = u[2] < Math.min(0.95, v.informed_prob * r.informed_mult);
        const direction = this.exo[this.t][7 + j] > 0 ? 1 : -1;
        this.darkPresent.push(u[0] < pPresent); this.darkContra.push(contra);
        this.darkInformedContra.push(informed && direction === -this.side);
        if (informed) {
          const size = sqrt(Math.min(1, contra / (0.05 * this.volume + 1e-9)));
          this.pendingAdverse += direction * this.cfg.informed_move * this.stepVol() * size;
        }
      });
    }
    darkFill(qty, j, res, ping) {
      const v = this.dark[j];
      let present = this.darkPresent[j];
      if (ping) present = present && this.uni[this.t][3] < 0.5;
      if (!present) return 0;
      const q = Math.min(qty, this.darkContra[j] * (ping ? 0.5 : 1));
      if (q <= 0) return 0;
      res.fees += v.taker_fee * q; res.dark += q;
      res.venue_fills[v.name] = (res.venue_fills[v.name] || 0) + q;
      let markout = 0;
      if (this.darkInformedContra[j]) {
        const size = sqrt(Math.min(1, this.darkContra[j] / (0.05 * this.volume + 1e-9)));
        markout = -this.cfg.informed_move * this.stepVol() * size * 1e4;
      }
      res.dark_markouts[v.name] = markout;
      res.adverse_cost += -markout * 1e-4 * this.mid() * q;
      return q;
    }
    passive(qty, idx, res, moveTicks, s0, contraFrac) {
      const tick = this.cfg.tick, side = this.side, limit = s0 - side * this.spreadTicks * tick / 2;
      const litFlow = this.volume * (1 - this.cfg.dark_volume_frac) * contraFrac;
      const ssum = idx.reduce((p, i) => p + this.litVol[i], 0);
      const through = side * moveTicks <= -this.spreadTicks / 2, away = Math.max(0, side * moveTicks);
      let filled = 0;
      for (const i of idx) {
        const qi = qty * this.litVol[i] / ssum;
        let f;
        if (through) f = qi; else {
          const avail = Math.max(0, litFlow * this.litVol[i] - this.joinDepth[i]);
          f = Math.min(qi, avail * exp(-0.7 * away));
        }
        if (f <= 0) continue;
        const v = this.lit[i];
        res.cost_vs_mid += side * (limit - s0) * f; res.fees += v.maker_fee * f;
        res.venue_fills[v.name] = (res.venue_fills[v.name] || 0) + f; filled += f;
      }
      res.passive += filled; return filled;
    }
    step(qty, route, style, forceComplete) {
      const c = this.cfg, r = this.regime;
      const res = { filled: 0, cost_vs_mid: 0, fees: 0, aggressive: 0, passive: 0, dark: 0, venue_fills: {},
        mid_before: this.mid(), mid_after: 0, d_exog: 0, d_transient: 0, d_permanent: 0, d_strategic: 0,
        d_adverse: 0, market_volume: this.volume, dark_markouts: {}, adverse_cost: 0, d_noise: 0 };
      const s0 = this.mid(); qty = Math.max(0, qty);
      this.darkEvents();
      const allLit = [...Array(this.nLit).keys()];
      let passiveReq = 0, passiveRoute = null;
      if (qty > 0) {
        if (forceComplete) this.walk(qty, allLit, res, true);
        else if (route === SPLIT_LIT || route < this.nLit) {
          const idx = route === SPLIT_LIT ? allLit : [route];
          if (style === AGGRESSIVE) this.walk(qty, idx, res, route === SPLIT_LIT);
          else { passiveReq = qty; passiveRoute = idx; }
        } else {
          const j = route - this.nLit, got = this.darkFill(qty, j, res, style === AGGRESSIVE);
          if (style === AGGRESSIVE && qty - got > 1e-9) this.walk(qty - got, allLit, res, true);
        }
      }
      const z = this.exo[this.t], sv = this.stepVol(), beta = r.imbalance_signal;
      let noise = sv * sqrt(Math.max(0, 1 - beta * beta)) * z[0];
      if (this.jump) noise += sv * r.jump_size * (z[6] > 0 ? 1 : -1);
      const dExog = sv * beta * tanh(this.I) / 0.46 + noise;
      res.d_noise = noise + this.pendingAdverse;
      const partAggr = res.aggressive / Math.max(this.volume, 1);
      let dTrans = 0, dPerm = 0, dStrat = 0;
      if (c.impact_feedback) {
        const nJ = c.transient_decay * this.J + this.side * c.transient_gamma * sv * partAggr;
        dTrans = nJ - this.J; this.J = nJ;
        this.qEff += res.aggressive + c.dark_impact_weight * res.dark;
        const nP = this.side * c.perm_eta * r.daily_vol * sqrt(this.qEff / c.adv);
        dPerm = nP - this.P; this.P = nP;
      }
      this.x += dExog; this.A += this.pendingAdverse;
      const moveTicks = (exp(this.x + this.J + this.P + this.D + this.A) - s0) / c.tick;
      if (passiveReq > 0) {
        const contra = 0.5 * (1 - 0.5 * tanh(this.I) * this.side);
        this.passive(passiveReq, passiveRoute, res, moveTicks, s0, contra);
        if (c.impact_feedback) {
          this.qEff += c.passive_impact_weight * res.passive;
          const nP = this.side * c.perm_eta * r.daily_vol * sqrt(this.qEff / c.adv);
          dPerm += nP - this.P; this.P = nP;
        }
      }
      const part = (res.aggressive + res.passive + res.dark) / Math.max(this.volume, 1);
      this.detector = c.detection_memory * this.detector + (1 - c.detection_memory) * part;
      const excess = Math.max(0, this.detector - c.detection_threshold);
      if (c.impact_feedback && excess > 0) {
        dStrat = this.side * c.strategic_strength * sv * excess;
        this.D += dStrat; this.I += this.side * 0.5 * excess;
      }
      res.filled = res.aggressive + res.passive + res.dark; res.mid_after = this.mid();
      res.d_exog = dExog; res.d_transient = dTrans; res.d_permanent = dPerm; res.d_strategic = dStrat;
      res.d_adverse = this.pendingAdverse;
      this.vwapNum += this.volume * 0.5 * (s0 + res.mid_after); this.vwapDen += this.volume;
      const phi = r.imbalance_persistence;
      this.I = phi * this.I + sqrt(1 - phi * phi) * 0.6 * z[1];
      if (c.impact_feedback) this.depleted = this.depleted.map(d => d * (1 - r.resilience));
      else this.depleted = this.depleted.map(() => 0);
      this.lastMult = this.volMult;
      this.maybeSwitch();
      this.t += 1;
      if (this.t <= this.nSteps) this.prepare();
      return res;
    }
    maybeSwitch() {
      const name = this.regime.name, i = SWITCH_ORDER.indexOf(name);
      if (i < 0 || this.uni[this.t][1] >= this.cfg.regime_switch_prob) return;
      const j = clip(i + (this.uni[this.t][2] < 0.5 ? 1 : -1), 0, SWITCH_ORDER.length - 1);
      this.regime = REGIMES[SWITCH_ORDER[j]];
    }
    marketVwap() { return this.vwapDen > 0 ? this.vwapNum / this.vwapDen : this.mid0; }
  }
  // Python's round() rounds halves to even.
  function roundHalfEven(x) { const f = Math.floor(x), d = x - f; if (d > 0.5) return f + 1; if (d < 0.5) return f; return f % 2 === 0 ? f : f + 1; }

  // -------------------------------------------------------- regime detector
  class Detector {
    constructor(refVol, refSpread) { this.refVol = Math.max(refVol, 1e-9); this.refSpread = refSpread; this.k = 0.5; this.ks = 0.25; this.h = 4; this.sVol = 0; this.sSpread = 0; this.ewma = this.refVol ** 2; }
    update(ret, spread) {
      const z2 = (ret / this.refVol) ** 2;
      this.sVol = Math.max(0, this.sVol + Math.log1p(z2) - Math.log1p(1) - this.k);
      this.sSpread = Math.max(0, this.sSpread + log(Math.max(spread, 1) / this.refSpread) - this.ks);
      this.ewma = 0.8 * this.ewma + 0.2 * ret * ret;
    }
    score() { return 1 - exp(-Math.max(this.sVol, this.sSpread) / this.h); }
    volRatio() { return sqrt(this.ewma) / this.refVol; }
  }

  // ------------------------------------------------------------ environment
  const ROUTES = VENUES.map(v => v.name).concat(['SPLIT_LIT']);
  class Env {
    constructor(cfg, task) { this.cfg = cfg || MARKET; this.task = task || TASK; this.nSteps = this.task.n_steps; this.nLit = 3; this.nDark = 2; }
    reset(sc) {
      this.sc = sc; this.sim = new Simulator(this.cfg, sc, this.nSteps); this.side = sc.side;
      this.X = sc.pct_adv * this.cfg.adv; this.R = this.X; this.S0 = this.sim.mid(); this.notional0 = this.S0 * this.X; this.t = 0;
      this.log = { spread: 0, fees: 0, timing: 0, transient: 0, permanent: 0, strategic: 0, info: 0, dark_adverse: 0, opportunity: 0,
        exec_notional: 0, executed: 0, aggressive: 0, passive: 0, dark: 0, venue: {} };
      const refVol = REGIMES.normal.daily_vol * sqrt(this.sim.dt / this.cfg.session_minutes);
      this.det = new Detector(refVol, REGIMES.normal.spread_ticks);
      this.lastRet = 0; this.lastVolumeRatio = 1; this.darkA = [1, 1]; this.darkB = [1, 1]; this.darkMk = [0, 0];
      this.path = [];
      return this.obs();
    }
    neutral() { return this.R / Math.max(1, this.nSteps - this.t); }
    decode(a) {
      const qty = Math.min(this.R, this.task.size_multipliers[a[0]] * this.neutral());
      return [qty, a[1] === ROUTES.length - 1 ? SPLIT_LIT : a[1], a[2]];
    }
    stepOrder(qty, route, style, extra) {
      const last = this.t === this.nSteps - 1;
      qty = Math.min(Math.max(qty, 0), this.R); if (last) qty = this.R;
      const sim = this.sim, side = this.side, St = sim.mid(), Rb = this.R;
      const res = sim.step(qty, route, style, last);
      const filled = Math.min(res.filled, this.R);
      this.R -= filled; if (this.R < 1e-6) this.R = 0;
      const Sn = res.mid_after, dS = Sn - St, lg = this.log;
      lg.spread += res.cost_vs_mid; lg.fees += res.fees;
      const comps = [['timing', res.d_exog], ['transient', res.d_transient], ['permanent', res.d_permanent], ['strategic', res.d_strategic], ['info', res.d_adverse]];
      let lin = 0;
      for (const [k, d] of comps) { const p = side * St * d * this.R; lin += p; lg[k] += p; }
      lg.timing += side * dS * this.R - lin;
      lg.dark_adverse += res.adverse_cost; lg.exec_notional += res.cost_vs_mid * side + St * filled;
      lg.executed += filled; lg.aggressive += res.aggressive; lg.passive += res.passive; lg.dark += res.dark;
      for (const k in res.venue_fills) lg.venue[k] = (lg.venue[k] || 0) + res.venue_fills[k];
      const stepCost = res.cost_vs_mid + res.fees + side * dS * this.R;
      let pen = 0;
      if (last && this.R > 0) { pen = this.task.unfilled_penalty_bps * 1e-4 * this.S0 * this.R; lg.opportunity += pen; }
      const reward = -(stepCost + pen) / this.notional0 * 1e4;
      this.path.push(Object.assign({ t: this.t, qty, filled, route, style, mid: St, midAfter: Sn, remaining: this.R,
        remainingBefore: Rb, venue: res.venue_fills, passive: res.passive, dark: res.dark, aggressive: res.aggressive,
        volume: res.market_volume, stepCostBps: (stepCost + pen) / this.notional0 * 1e4, regime: sim.regime.name }, extra || {}));
      this.lastRet = log(Sn / St); this.det.update(this.lastRet, sim.spreadTicks);
      this.lastVolumeRatio = res.market_volume / Math.max(sim.expectedStepVolume(this.t), 1);
      if (route >= this.nLit && route < this.nLit + this.nDark && qty > 0) {
        const j = route - this.nLit, got = res.dark > 0;
        this.darkA[j] += got ? 1 : 0; this.darkB[j] += got ? 0 : 1;
        if (got) this.darkMk[j] = 0.7 * this.darkMk[j] + 0.3 * (res.dark_markouts[VENUES[route].name] || 0);
      }
      this.t += 1;
      const done = this.t >= this.nSteps || this.R <= 0;
      return { obs: this.obs(), reward, done };
    }
    obs() {
      const sim = this.sim, sn = sim.snapshot(), stepsLeft = Math.max(1, this.nSteps - this.t);
      const timeFrac = stepsLeft / this.nSteps, inv = this.R / this.X, neutral = Math.max(this.neutral(), 1);
      let ev = 0; for (let k = this.t; k < this.nSteps; k++) ev += sim.expectedStepVolume(k);
      const need = this.R / Math.max(ev, 1), retA = this.side * log(sim.mid() / this.S0);
      const o = new Array(OBS_DIM);
      o[0] = timeFrac; o[1] = inv; o[2] = inv - timeFrac; o[3] = log(need + 1e-3) / 3; o[4] = sn.spreadTicks / 5;
      o[5] = clip(retA / (this.det.refVol * sqrt(this.nSteps)), -5, 5);
      o[6] = clip(this.side * this.lastRet / this.det.refVol, -5, 5);
      o[7] = log(this.det.volRatio() + 1e-3);
      for (let i = 0; i < 3; i++) {
        o[8 + i] = sn.imbalance[i];
        o[11 + i] = log(sn.takeDepth[i] / neutral + 1e-3) / 3;
        o[14 + i] = log(sn.joinDepth[i] / neutral + 1e-3) / 3;
      }
      for (let j = 0; j < 2; j++) { o[17 + j] = this.darkA[j] / (this.darkA[j] + this.darkB[j]); o[19 + j] = clip(this.darkMk[j] / 10, -3, 3); }
      o[21] = log(this.lastVolumeRatio + 1e-3); o[22] = this.det.score();
      o[23] = sn.depletion.reduce((p, q) => p + q, 0) / sn.depletion.length;
      o[24] = this.sc.pct_adv * 5; o[25] = log(this.sc.horizon) / log(240);
      return o;
    }
    summary() {
      const lg = this.log, bps = x => x / this.notional0 * 1e4;
      const total = lg.spread + lg.fees + lg.timing + lg.transient + lg.permanent + lg.strategic + lg.info + lg.opportunity;
      const avg = lg.executed > 0 ? lg.exec_notional / lg.executed : this.S0, vwap = this.sim.marketVwap();
      const out = { is_bps: bps(total), spread_bps: bps(lg.spread), fees_bps: bps(lg.fees), timing_bps: bps(lg.timing),
        transient_bps: bps(lg.transient), permanent_bps: bps(lg.permanent), strategic_bps: bps(lg.strategic),
        info_bps: bps(lg.info), opportunity_bps: bps(lg.opportunity),
        vwap_slippage_bps: lg.executed > 0 ? this.side * (avg - vwap) / vwap * 1e4 : 0,
        fill_rate: lg.executed / this.X, passive_frac: lg.passive / Math.max(lg.executed, 1e-9),
        dark_frac: lg.dark / Math.max(lg.executed, 1e-9), aggressive_frac: lg.aggressive / Math.max(lg.executed, 1e-9) };
      VENUES.forEach(v => { out['venue_' + v.name] = (lg.venue[v.name] || 0) / Math.max(lg.executed, 1e-9); });
      return out;
    }
  }

  // ------------------------------------------------------------- the network
  function decodeWeights(meta, b64) {
    let bytes;
    if (typeof atob === 'function') { const s = atob(b64); bytes = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) bytes[i] = s.charCodeAt(i); }
    else bytes = new Uint8Array(Buffer.from(b64, 'base64'));
    const all = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4), W = {};
    for (const k in meta.tensors) { const m = meta.tensors[k]; W[k] = { shape: m.shape, data: all.subarray(m.offset, m.offset + m.size) }; }
    return W;
  }
  function linear(W, b, x) { // W: (out, in) row-major
    const out = W.shape[0], inn = W.shape[1], y = new Float64Array(out);
    for (let o = 0; o < out; o++) { let s = b.data[o]; const row = o * inn; for (let i = 0; i < inn; i++) s += W.data[row + i] * x[i]; y[o] = s; }
    return y;
  }
  const sigm = x => 1 / (1 + exp(-x));
  class Policy {
    constructor(model) {
      this.W = decodeWeights(model, model.weights_b64); this.H = model.hidden; this.recurrent = model.recurrent; this.dims = model.action_dims;
    }
    initial() { return new Float64Array(this.H); }
    forward(o, h) {
      const W = this.W, H = this.H;
      const e1 = linear(W['enc.0.weight'], W['enc.0.bias'], o).map(tanh);
      const e = linear(W['enc.2.weight'], W['enc.2.bias'], e1).map(tanh);
      let z = e, hn = h;
      if (this.recurrent) {
        const gi = linear(W['gru.weight_ih_l0'], W['gru.bias_ih_l0'], e), gh = linear(W['gru.weight_hh_l0'], W['gru.bias_hh_l0'], h);
        hn = new Float64Array(H);
        for (let i = 0; i < H; i++) {
          const r = sigm(gi[i] + gh[i]), u = sigm(gi[H + i] + gh[H + i]);
          const n = tanh(gi[2 * H + i] + r * gh[2 * H + i]);
          hn[i] = (1 - u) * n + u * h[i];
        }
        z = new Float64Array(2 * H); z.set(e, 0); z.set(hn, H);
      }
      const logits = this.dims.map((_, k) => linear(W[`heads.${k}.weight`], W[`heads.${k}.bias`], z));
      return { logits, h: hn };
    }
  }
  const argmax = a => { let b = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[b]) b = i; return b; };
  const softmax = a => { const m = Math.max(...a), e = Array.from(a, x => exp(x - m)), s = e.reduce((p, q) => p + q, 0); return e.map(x => x / s); };

  // ------------------------------------------------------------- strategies
  const S = {};
  S.TWAP = () => ({ name: 'TWAP', reset() {}, act(env) { return [env.R / (env.nSteps - env.t), SPLIT_LIT, AGGRESSIVE]; } });
  S.VWAP = () => ({ name: 'VWAP', reset(env) {
    this.w = []; for (let k = 0; k < env.nSteps; k++) this.w.push(intradayProfile(Math.min(env.sc.start_frac + (k + 0.5) * env.sim.dt / env.cfg.session_minutes, 1)));
  }, act(env) { const w = this.w.slice(env.t), s = w.reduce((p, q) => p + q, 0); return [env.R * w[0] / s, SPLIT_LIT, AGGRESSIVE]; } });
  S.POV = () => ({ name: 'POV', reset(env) {
    let e = 0; for (let k = 0; k < env.nSteps; k++) e += env.sim.expectedStepVolume(k);
    this.rate = Math.min(0.5, 1.1 * env.X / e); this.lastVol = env.sim.expectedStepVolume(0);
  }, act(env) { const q = this.rate * this.lastVol; this.lastVol = env.sim.volume; return [q, SPLIT_LIT, AGGRESSIVE]; } });
  S.AC = (k = 1.5) => ({ name: `AC(kT=${k})`, reset(env) {
    this.traj = []; for (let i = 0; i <= env.nSteps; i++) this.traj.push(env.X * Math.sinh(k * (1 - i / env.nSteps)) / Math.sinh(k));
  }, act(env) { return [Math.max(0, env.R - this.traj[env.t + 1]), SPLIT_LIT, AGGRESSIVE]; } });
  S.HeuristicSOR = () => ({ name: 'HeuristicSOR', reset() {}, act(env, o) {
    const n = env.nSteps, t = env.t, neutral = env.R / (n - t), deficit = env.R - neutral - env.X * (n - t - 1) / n;
    const imb = (o[8] + o[9] + o[10]) / 3;
    if (deficit > 0.5 * env.X / n) return [neutral + deficit, SPLIT_LIT, AGGRESSIVE];
    if (imb > 0.3) return [neutral, SPLIT_LIT, AGGRESSIVE];
    if (t % 3 === 0) return [neutral, env.nLit, AGGRESSIVE];
    return [neutral, SPLIT_LIT, PASSIVE];
  } });
  const ML_FEATURES = [5, 6, 7, 8, 9, 10, 21, 22];
  S.MLSignal = (w) => ({ name: 'MLSignal', reset() {}, act(env, o) {
    const n = env.nSteps, t = env.t, neutral = env.R / (n - t), deficit = env.R - neutral - env.X * (n - t - 1) / n;
    let s = w[0]; ML_FEATURES.forEach((f, i) => { s += w[i + 1] * o[f]; }); const p = 1 / (1 + exp(-s));
    this.p = p;
    if (deficit > 0.5 * env.X / n) return [neutral + deficit, SPLIT_LIT, AGGRESSIVE];
    if (p > 0.6) return [1.5 * neutral, SPLIT_LIT, AGGRESSIVE];
    if (p < 0.4) return [neutral, SPLIT_LIT, PASSIVE];
    return [neutral, SPLIT_LIT, AGGRESSIVE];
  } });
  S.PPO = (policy, name = 'PPO-SOR') => ({ name, reset() { this.h = policy.initial(); }, act(env, o) {
    const f = policy.forward(Float32Array.from(o), this.h); this.h = f.h;
    const a = f.logits.map(argmax); this.lastAction = a; this.lastProbs = f.logits.map(softmax);
    return env.decode(a);
  } });

  function runStrategy(env, strat, sc) {
    let o = env.reset(sc); strat.reset(env);
    let done = false;
    while (!done) {
      const order = strat.act(env, o);
      const extra = { obs: o.slice(), action: strat.lastAction ? strat.lastAction.slice() : null,
        probs: strat.lastProbs ? strat.lastProbs.map(p => p.slice()) : null };
      const r = env.stepOrder(order[0], order[1], order[2], extra); o = r.obs; done = r.done;
    }
    return { summary: env.summary(), path: env.path, X: env.X, S0: env.S0, side: env.side };
  }

  function sampleScenario(rng, opts) {
    const reg = REGIMES[opts.regime || 'normal'], t = TASK;
    let horizon, pct, start;
    for (let i = 0; i < 100; i++) {
      horizon = opts.horizon || exp(log(t.horizon_range[0]) + rng.random() * (log(t.horizon_range[1]) - log(t.horizon_range[0])));
      pct = opts.pct_adv || exp(log(t.pct_adv_range[0]) + rng.random() * (log(t.pct_adv_range[1]) - log(t.pct_adv_range[0])));
      start = opts.start_frac !== undefined ? opts.start_frac : rng.random() * Math.max(0, 1 - horizon / MARKET.session_minutes);
      if (opts.pct_adv || pct * MARKET.adv <= t.max_participation * expectedVolume(start, horizon, MARKET.session_minutes, MARKET.adv, reg.volume_mult)) break;
    }
    const side = opts.side || (rng.random() < 0.5 ? 1 : -1);
    return { regime: reg, side, pct_adv: pct, horizon, start_frac: start, seed: rng.int(2147483647) };
  }

  const api = { VENUES, REGIMES, MARKET, TASK, ROUTES, PASSIVE, AGGRESSIVE, SPLIT_LIT, Simulator, Env, Policy,
    strategies: S, runStrategy, sampleScenario, makeRng, expectedVolume, intradayProfile };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.SOR = api;
})(typeof self !== 'undefined' ? self : this);
