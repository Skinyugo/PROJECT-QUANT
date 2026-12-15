// Python-vs-JavaScript parity test, run by `python scripts/export_app.py --check`.
// Replays Python test scenarios with the same random arrays and compares every
// strategy's implementation shortfall, and the first observation vector.
const fs = require('fs');
const SOR = require('./engine.js');
const fixture = JSON.parse(fs.readFileSync(process.argv[2]));
const model = JSON.parse(fs.readFileSync(process.argv[3]));
const policy = new SOR.Policy(model);
const S = SOR.strategies;
const strategies = [S.TWAP(), S.VWAP(), S.POV(), S.AC(1.5), S.HeuristicSOR(), S.MLSignal(model.ml_weights), S.PPO(policy)];
let worst = 0, worstObs = 0, fail = 0;
for (const [n, rec] of fixture.entries()) {
  const sc = Object.assign({}, rec.scenario, { exo: rec.exo, uni: rec.uni });
  const env = new SOR.Env();
  const o0 = env.reset(sc);
  o0.forEach((v, i) => { worstObs = Math.max(worstObs, Math.abs(v - rec.obs0[i])); });
  for (const s of strategies) {
    const py = rec.is_bps[s.name], js = SOR.runStrategy(env, s, sc).summary.is_bps;
    const d = Math.abs(py - js);
    worst = Math.max(worst, d);
    if (d > 1e-3) { fail++; console.log(`MISMATCH scenario ${n} ${s.name}: python ${py.toFixed(5)} js ${js.toFixed(5)}`); }
  }
}
console.log(`scenarios ${fixture.length}, strategies ${strategies.length}; max |IS diff| ${worst.toExponential(2)} bps; max |obs0 diff| ${worstObs.toExponential(2)}`);
process.exit(fail ? 1 : 0);
