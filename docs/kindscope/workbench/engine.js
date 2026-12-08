// The page's side of the engine: loads the WASM build of experiments/kindscope/wasm and the published
// model.safetensors (unchanged bytes), and exposes the forward pass, the 13 writes, the interventions and the
// reverse pass. No dependency. Runs in a browser and in node.
export const D = 192, NH = 4, NL = 6, V = 256, CTX = 256, FF = 768, NS = 13;
export const SITES = ["embed", ...Array.from({ length: NL }, (_, i) => [`attn${i}`, `mlp${i}`]).flat()];
export const OP = { ZERO: 0, ADD: 1, REPLACE: 2, PROJECT_OUT: 3, HEAD_ZERO: 4, SCALE: 5, READ: 6 };
export const TENSORS = ["wte.weight", "wpe.weight",
  ...Array.from({ length: NL }, (_, i) => ["ln1.weight", "ln1.bias", "attn.qkv.weight", "attn.proj.weight", "ln2.weight", "ln2.bias",
    "mlp.fc.weight", "mlp.proj.weight"].map((n) => `blocks.${i}.${n}`)).flat(),
  "ln_f.weight", "ln_f.bias", "head.weight"];

/** Parse a safetensors file: { name: Float32Array view } (little-endian F32 only, which is all this model holds). */
export function readSafetensors(buffer) {
  const dv = new DataView(buffer);
  const n = Number(dv.getBigUint64(0, true));
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, n)));
  const out = {};
  for (const [name, t] of Object.entries(header)) {
    if (name === "__metadata__") continue;
    if (t.dtype !== "F32") throw new Error(`${name}: dtype ${t.dtype}, expected F32`);
    const [a, b] = t.data_offsets;
    out[name] = new Float32Array(buffer.slice(8 + n + a, 8 + n + b));
  }
  return out;
}

export async function createEngine(wasmBytes, modelBuffer) {
  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const x = instance.exports;
  if (x.ks_init() !== TENSORS.length) throw new Error("the engine and the page disagree on the tensor list");
  const f32 = (ptr, len) => new Float32Array(x.memory.buffer, ptr, len);
  const tensors = readSafetensors(modelBuffer);
  const original = {};
  TENSORS.forEach((name, id) => {
    const src = tensors[name];
    if (!src || src.length !== x.ks_weight_len(id)) throw new Error(`${name}: missing or the wrong size`);
    f32(x.ks_weight_ptr(id), src.length).set(src);
    original[id] = src;
  });
  x.ks_sync(-1);
  const vecsLen = x.ks_vecs_len();
  let T = 0;
  const api = {
    exports: x,
    /** Set the bytes to read (at most 256) and clear nothing else. */
    setBytes(bytes) {
      T = Math.min(bytes.length, CTX);
      new Uint8Array(x.memory.buffer, x.ks_tokens_ptr(), CTX).set(bytes.slice(0, T));
      return T;
    },
    get T() { return T; },
    clearOps() { x.ks_ops_clear(); },
    /** slot: which of the 64 vector slots holds this op's direction (set with setVec). */
    op(site, pos, kind, { head = 0, alpha = 0, slot = 0 } = {}) { x.ks_op(site, pos, kind, head, alpha, slot * D); },
    setVec(slot, v) {
      if ((slot + 1) * D > vecsLen) throw new Error("no such vector slot");
      f32(x.ks_vecs_ptr() + 4 * slot * D, D).set(v);
    },
    forward() { x.ks_forward(T); },
    logits(pos) { return f32(x.ks_logits_ptr() + 4 * pos * V, V); },
    /** Probabilities of the next byte after position pos. */
    probs(pos) {
      const l = api.logits(pos); let mx = -Infinity;
      for (let i = 0; i < V; i++) if (l[i] > mx) mx = l[i];
      const p = new Float64Array(V); let s = 0;
      for (let i = 0; i < V; i++) { p[i] = Math.exp(l[i] - mx); s += p[i]; }
      for (let i = 0; i < V; i++) p[i] /= s;
      return p;
    },
    logp(pos, byte) { return x.ks_logp(pos, byte); },
    write(site, pos) { return f32(x.ks_writes_ptr() + 4 * ((site * CTX + pos) * D), D); },
    state(site, pos) { return f32(x.ks_states_ptr() + 4 * ((site * CTX + pos) * D), D); },
    /** Attention of block l, head h, from position p: weights over positions 0..p. */
    attention(l, h, p) { return f32(x.ks_att_ptr() + 4 * (((l * NH + h) * CTX + p) * CTX), p + 1); },
    /** Reverse pass for sum coef * log p(byte | pos) over targets [[pos, byte, coef], ...], on the last forward. */
    backward(targets) {
      x.ks_targets_clear();
      for (const [pos, byte, coef] of targets) x.ks_target(pos, byte, coef);
      x.ks_backward();
    },
    gwrite(site, pos) { return f32(x.ks_gwrites_ptr() + 4 * ((site * CTX + pos) * D), D); },
    weight(id) { return f32(x.ks_weight_ptr(id), x.ks_weight_len(id)); },
    grad(id) { return f32(x.ks_grad_ptr(id), x.ks_weight_len(id)); },
    sync(id = -1) { x.ks_sync(id); },
    /** Put back the published weights (one tensor, or all). */
    reset(id = -1) {
      for (const k of id < 0 ? Object.keys(original) : [id]) api.weight(Number(k)).set(original[k]);
      x.ks_sync(id);
    },
    original(id) { return original[id]; },
  };
  return api;
}
