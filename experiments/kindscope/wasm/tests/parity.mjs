// Parity of the WASM engine against tests/ref.py's NumPy float64 forward pass and finite differences.
// Usage: node parity.mjs <engine.wasm> <model.safetensors> <ref.json>
import { readFileSync } from "node:fs";
import { createEngine, D, TENSORS } from "../../../../docs/kindscope/workbench/engine.js";
const [wasm, model, refp] = process.argv.slice(2);
const mb = readFileSync(model);
const eng = await createEngine(readFileSync(wasm), mb.buffer.slice(mb.byteOffset, mb.byteOffset + mb.byteLength));
const ref = JSON.parse(readFileSync(refp, "utf8"));
const direction = (n, seed) => Float64Array.from({ length: n }, (_, i) => Math.sin(i * 12.9898 + seed * 78.233) * 0.5 + Math.cos(i * 0.618 + seed));
const unit = (v) => { const s = Math.hypot(...v); return v.map((a) => a / s); };
[1, 2, 3].forEach((s, k) => eng.setVec(k, unit(direction(D, s))));
let worst = { logit: 0, write: 0, obj: 0, gw: 0, gp: 0 }, fail = 0;
const t0 = performance.now();
ref.cases.forEach((c, ci) => {
  const T = eng.setBytes(Uint8Array.from(c.tokens));
  eng.clearOps();
  for (const [site, pos, kind, head, alpha, slot] of c.ops) eng.op(site, pos, kind, { head, alpha, slot });
  eng.forward();
  const dmax = (a, b) => a.reduce((m, v, i) => Math.max(m, Math.abs(v - b[i])), 0);
  const dl = Math.max(dmax(eng.logits(T - 1), c.logits_last), dmax(eng.logits(T >> 1), c.logits_mid));
  let dw = 0;
  for (let s = 0; s < 13; s++) dw = Math.max(dw, dmax(eng.write(s, T - 1), c.write_last[s]));
  const obj = c.targets.reduce((a, [p, b, co]) => a + co * eng.logp(p, b), 0);
  eng.backward(c.targets);
  let dgw = 0, dgp = 0;
  for (const [site, pos, fd] of c.fd_write) {
    const u = direction(D, 100 + site + pos), g = eng.gwrite(site, pos);
    let an = 0; for (let i = 0; i < D; i++) an += g[i] * u[i];
    dgw = Math.max(dgw, Math.abs(an - fd) / Math.max(1e-3, Math.abs(fd)));
  }
  for (const [tid, fd] of c.fd_weight) {
    const g = eng.grad(tid), u = direction(g.length, 7 + tid);
    let an = 0; for (let i = 0; i < g.length; i++) an += g[i] * u[i];
    dgp = Math.max(dgp, Math.abs(an - fd) / Math.max(1e-3, Math.abs(fd)));
  }
  worst = { logit: Math.max(worst.logit, dl), write: Math.max(worst.write, dw), obj: Math.max(worst.obj, Math.abs(obj - c.obj)), gw: Math.max(worst.gw, dgw), gp: Math.max(worst.gp, dgp) };
  const ok = dl < 2e-3 && dw < 2e-3 && Math.abs(obj - c.obj) < 1e-3 && dgw < 2e-2 && dgp < 2e-2;
  if (!ok) fail++;
  console.log(`case ${ci} T=${T} ops=${c.ops.length}: logits ${dl.toExponential(2)} writes ${dw.toExponential(2)} objective ${Math.abs(obj - c.obj).toExponential(2)} grad(write) ${dgw.toExponential(2)} grad(weight) ${dgp.toExponential(2)} ${ok ? "ok" : "FAIL"}`);
});
console.log(`worst: ${JSON.stringify(worst)}; ${fail} failing of ${ref.cases.length}; ${(performance.now() - t0).toFixed(0)} ms`);
// timing of one full-length forward and backward
eng.setBytes(Uint8Array.from({ length: 256 }, (_, i) => 97 + (i % 26))); eng.clearOps();
let t = performance.now(); eng.forward(); const tf = performance.now() - t;
t = performance.now(); eng.backward([[255, 32, 1]]); const tb = performance.now() - t;
eng.setBytes(Uint8Array.from({ length: 64 }, (_, i) => 97 + (i % 26)));
t = performance.now(); eng.forward(); const tf64 = performance.now() - t;
console.log(`forward 256 bytes ${tf.toFixed(0)} ms, backward ${tb.toFixed(0)} ms; forward 64 bytes ${tf64.toFixed(0)} ms`);
process.exit(fail ? 1 : 0);
