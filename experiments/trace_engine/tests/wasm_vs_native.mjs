// node tests/wasm_vs_native.mjs <engine.wasm> <core.f32> <q> <atoms> <text> <nbytes> <native_out.f32>
// runs the WebAssembly build on the same core and bytes and compares every logit with the native build, bit for bit
import fs from "fs";
const [wasmPath, corePath, q, atoms, textPath, nb, nativePath] = process.argv.slice(2);
const { instance } = await WebAssembly.instantiate(fs.readFileSync(wasmPath), {});
const ex = instance.exports;
const core = new Float32Array(fs.readFileSync(corePath).buffer.slice(0));
const p = ex.core_buf(core.length);
new Float32Array(ex.memory.buffer, p, core.length).set(core);
ex.init(+q, +atoms);
const text = fs.readFileSync(textPath), n = +nb;
const nat = new Uint32Array(fs.readFileSync(nativePath).buffer.slice(0));
let diff = 0, maxabs = 0; const t0 = performance.now();
for (let t = 0; t < n; t++) {
  const lp = ex.step(text[t]);
  const w = new Uint32Array(ex.memory.buffer, lp, 256), wf = new Float32Array(ex.memory.buffer, lp, 256);
  for (let i = 0; i < 256; i++) {
    const a = nat[t * 256 + i];
    if (w[i] !== a) { diff++; const nf = new Float32Array(new Uint32Array([a]).buffer)[0]; maxabs = Math.max(maxabs, Math.abs(wf[i] - nf)); }
  }
}
console.log(JSON.stringify({ bytes: n, logits: n * 256, bit_differences: diff, max_abs_difference: maxabs, wasm_ms: performance.now() - t0 }));
