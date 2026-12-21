// node gw_vs_native.mjs <gw.wasm> <core.f32> <q> <atoms> <native_out.f32> <op> ...   op = <bytes file>:<n> | reset
// Holon's standalone GoldWorm kernel (SPEC_GOLDWORM section 6 exports) on the same core and bytes as RATCHET's native
// trace engine; every logit compared bit for bit. The host does no arithmetic on a logit.
import fs from "fs"; import crypto from "crypto";
const [wasmPath, corePath, q, atoms, nativePath, ...ops] = process.argv.slice(2);
const wb = fs.readFileSync(wasmPath);
const mod = new WebAssembly.Module(wb);
if (WebAssembly.Module.imports(mod).length) throw new Error("module has imports");
const ex = new WebAssembly.Instance(mod, {}).exports;
const core = new Float32Array(fs.readFileSync(corePath).buffer.slice(0));
new Float32Array(ex.memory.buffer, ex.gw_core_base(), core.length).set(core);
if (ex.gw_core(+q, +atoms) === 0) throw new Error("gw_core refused, why " + ex.gw_why());
const nat = new Uint32Array(fs.readFileSync(nativePath).buffer.slice(0));
let diff = 0, steps = 0; const chunks = []; const t0 = performance.now();
for (const op of ops) {
  if (op === "reset") { ex.gw_reset(); continue; }
  const i = op.lastIndexOf(":"), text = fs.readFileSync(op.slice(0, i)), n = +op.slice(i + 1);
  for (let t = 0; t < n; t++) {
    const lp = ex.gw_step(text[t]);
    if (lp === 0) throw new Error(`gw_step refused at step ${steps}, why ${ex.gw_why()}`);
    const w = new Uint32Array(ex.memory.buffer, lp, 256);
    for (let k = 0; k < 256; k++) if (w[k] !== nat[steps * 256 + k]) diff++;
    chunks.push(Buffer.from(new Uint8Array(ex.memory.buffer, lp, 1024))); steps++;
  }
}
const ms = performance.now() - t0;
if (nat.length !== steps * 256) throw new Error(`native file has ${nat.length} logits, kernel wrote ${steps * 256}`);
console.log(JSON.stringify({ wasm_sha256: crypto.createHash("sha256").update(wb).digest("hex").slice(0, 8), steps, logits: steps * 256,
  bit_differences: diff, logits_sha256: crypto.createHash("sha256").update(Buffer.concat(chunks)).digest("hex"), ms_per_byte: +(ms / steps).toFixed(3), refusals: ex.gw_refusals() }));
