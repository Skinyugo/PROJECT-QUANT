// Check the JavaScript engine against the Python simulator, week by week.
//   node sim/web/parity.cjs        (after python -m sim.build_web)
const fs = require("fs");
const path = require("path");
const E = require("./engine.js");

const B = JSON.parse(fs.readFileSync(path.join(__dirname, "dist", "data.json"), "utf8"));
const eng = E.create(B);
const d = B.defaults;
const cases = {
  agents: { strategy: "agents", tilt: d.tilt },
  agents_eq: { strategy: "agents", tilt: 0 },
  agents_norisk: { strategy: "agents", tilt: d.tilt, useRisk: false },
};
for (const k of Object.keys(B.benchmarks)) cases[k] = { strategy: k };

let worst = 0, failed = 0;
for (const split of ["val", "test"]) {
  const [t0, t1] = B.splits[split];
  for (const [k, params] of Object.entries(cases)) {
    const ref = B.parity[`${k}/${split}`];
    const res = eng.simulate(Object.assign({}, d, params), t0, t1);
    let diff = 0;
    for (let i = 0; i < ref.length; i++) diff = Math.max(diff, Math.abs(res.ret[i] - ref[i]));
    const cumJs = res.equity[res.equity.length - 1];
    const cumPy = ref.reduce((a, r) => a * (1 + r), 1);
    const ok = res.ret.length === ref.length && diff < 1e-9;
    worst = Math.max(worst, diff);
    if (!ok) failed++;
    console.log(`${ok ? "ok  " : "FAIL"} ${split.padEnd(4)} ${k.padEnd(20)} weeks ${String(res.ret.length).padStart(3)}  max weekly diff ${diff.toExponential(1)}  growth JS ${cumJs.toFixed(6)} / Python ${cumPy.toFixed(6)}`);
  }
}
console.log(failed ? `${failed} case(s) differ` : `all cases match (worst weekly difference ${worst.toExponential(1)})`);
process.exit(failed ? 1 : 0);
