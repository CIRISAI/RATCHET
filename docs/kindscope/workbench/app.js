// The Kindscope page: a scenario (a sentence, the sentence with one thing changed, two ways it could go on), the
// trace of that one change through the model's 13 steps, actions at one cell, a change to the weights, and the
// tested predictions from the HSL register. Everything is computed here by ./engine.js; the grid is drawn with
// holon-draw (../../explorer/holon-draw, byte copies of CIRISHolon's).
import { createEngine, D, NS, OP, TENSORS } from "./engine.js";
import { createStage } from "../../explorer/holon-draw/screen.js";
import { renderRead1 } from "./read1.js";
import { renderFold } from "./fold.js";
import { renderMethod } from "./method.js";

const $ = (id) => document.getElementById(id);
const el = (tag, attrs = {}, ...kids) => {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") n.className = v; else if (k === "html") n.innerHTML = v; else if (k.startsWith("on")) n.addEventListener(k.slice(2), v); else n.setAttribute(k, v);
  }
  for (const k of kids) n.append(k);
  return n;
};
const enc = (s) => new TextEncoder().encode(s);
const dec = (b) => new TextDecoder().decode(b);
const tick = () => new Promise((r) => setTimeout(r, 0));
const PRE = "<|endoftext|>\n\n"; // the stories the model was trained on start this way
const STEP_NAMES = ["letters", ...Array.from({ length: 6 }, (_, i) => [`look back ${i + 1}`, `rewrite ${i + 1}`]).flat()];
const STEP_TECH = ["embed", ...Array.from({ length: 6 }, (_, i) => [`attn${i}`, `mlp${i}`]).flat()];

const PRESETS = [
  { id: "her", label: "Her or his", a: "Lily went to the park with", b: "Jack went to the park with", x: " her", y: " his" },
  { id: "were", label: "Were or was", a: "The boys", b: "The girl", x: " were", y: " was" },
  { id: "name", label: "Which name", a: "Mia had a red ball. One day,", b: "Tom had a red ball. One day,", x: " Mia", y: " Tom" },
  { id: "they", label: "Two or one", a: "Tom and Sam", b: "Tom the cat", x: " were", y: " was" },
  { id: "wrong", label: "One it gets wrong", a: "The cats in the box", b: "The bird in the box", x: " were", y: " was" },
];

let eng = null, hsl = null, stage = null;
const S = { a: "", b: "", x: "", y: "", preset: "her", mode: "state", sel: null };
let R = null;          // what was computed for the scenario
let job = 0;           // the newest computation; older ones stop
let edit = { pct: 0, which: "all", grads: null, key: "" };

// ---------------------------------------------------------------- the model's answer
/** The bytes to run for a sentence, and the two bytes the answer is read between. */
function prep(text, x, y) {
  let k = 0;
  while (k < x.length && k < y.length && x[k] === y[k]) k++;
  if (k >= x.length || k >= y.length) return null;
  const shown = text + x.slice(0, k);
  return { bytes: enc(PRE + shown), shown: enc(shown), off: enc(PRE).length, xa: enc(x[k])[0], ya: enc(y[k])[0], k };
}
function run(p, ops = []) {
  eng.setBytes(p.bytes); eng.clearOps();
  ops.forEach((o, i) => { if (o.vec) eng.setVec(i, o.vec); eng.op(o.site, o.pos, o.kind, { alpha: o.alpha ?? 1, head: o.head ?? 0, slot: i }); });
  eng.forward();
  const pr = eng.probs(p.bytes.length - 1);
  return { lo: Math.log(pr[p.xa] / pr[p.ya]), share: pr[p.xa] / (pr[p.xa] + pr[p.ya]), both: pr[p.xa] + pr[p.ya] };
}
function capture(p) {
  const T = p.bytes.length, st = [], wr = [];
  for (let s = 0; s < NS; s++) { st.push([]); wr.push([]); for (let q = 0; q < T; q++) { st[s].push(Float32Array.from(eng.state(s, q))); wr[s].push(Float32Array.from(eng.write(s, q))); } }
  return { st, wr };
}
function goesOn(text, n = 22) {
  const b = Array.from(enc(PRE + text)), start = b.length;
  for (let i = 0; i < n && b.length < 250; i++) {
    eng.setBytes(Uint8Array.from(b)); eng.clearOps(); eng.forward();
    const p = eng.probs(b.length - 1); let m = 0;
    for (let j = 1; j < 256; j++) if (p[j] > p[m]) m = j;
    b.push(m);
  }
  return dec(Uint8Array.from(b.slice(start)));
}
const pct = (v) => (v * 100).toFixed(v > 0.995 || v < 0.005 ? 1 : 0) + "%";
const norm = (v) => Math.sqrt(v.reduce((a, q) => a + q * q, 0));
const unit = (v) => { const n = norm(v) || 1; return Float32Array.from(v, (q) => q / n); };
const dotp = (a, b) => a.reduce((s, q, i) => s + q * b[i], 0);

/** The split bar: the share of the first way among the two. ghost: where it was before (a thin mark). */
function balance(share, x, y, ghost = null) {
  const t = el("div", { class: "track" }, el("i", { style: `width:${(share * 100).toFixed(1)}%` }));
  if (ghost !== null) t.append(el("u", { style: `left:calc(${(ghost * 100).toFixed(1)}% - 1px)`, title: `before: ${pct(ghost)}` }));
  return el("div", { class: "bal", "data-b": "Metric" }, el("span", { class: "lx" }, `${x.trim()} ${pct(share)}`), t, el("span", { class: "ly" }, `${y.trim()} ${pct(1 - share)}`));
}

// ---------------------------------------------------------------- the scenario
async function compute(keepWeights = false) {
  const my = ++job;
  if (!keepWeights) { eng.reset(); edit.pct = 0; }
  R = null; S.sel = null;
  renderSheet(); drawGrid();
  const out = $("scenario-out"); out.textContent = "";
  $("grid-state").textContent = "";
  const pa = prep(S.a, S.x, S.y), pb = prep(S.b, S.x, S.y);
  if (!S.a || !S.b || !pa || !pb) { out.append(el("div", { class: "state", "data-b": "StateBlock" }, "Give two sentences and two different ways to go on.")); return; }
  if (pa.bytes.length > 150) { out.append(el("div", { class: "state err" }, "Keep the sentence under about 130 letters. The model reads at most 256.")); return; }
  const rb = run(pb), cb = capture(pb), ra = run(pa), ca = capture(pa);
  eng.backward([[pa.bytes.length - 1, pa.xa, 1], [pa.bytes.length - 1, pa.ya, -1]]);
  const T = pa.bytes.length, grad = [];
  for (let s = 0; s < NS; s++) { grad.push([]); for (let q = 0; q < T; q++) grad[s].push(Float32Array.from(eng.gwrite(s, q))); }
  R = { pa, pb, ra, rb, ca, cb, grad, same: pa.bytes.length === pb.bytes.length, cells: {}, done: { state: 0, write: 0 } };
  out.append(el("p", { class: "who" }, "The model's answer for ", el("code", {}, S.a)), balance(ra.share, S.x, S.y),
    el("p", { class: "who" }, "and for ", el("code", {}, S.b)), balance(rb.share, S.x, S.y));
  const other = 1 - ra.both;
  if (other > 0.5) out.append(el("p", { class: "goes" }, `Neither is what the model would most likely write here: together they get ${pct(ra.both)}.`));
  const go = el("p", { class: "goes" }, "Left alone it goes on: …"); out.append(go);
  await tick(); if (my !== job) return;
  const ga = goesOn(S.a), gb = goesOn(S.b);
  if (my !== job) return;
  go.textContent = ""; go.append("Left alone they go on: ", el("code", {}, ga), " and ", el("code", {}, gb));
  if (!keepWeights) { edit.base = ra.share; renderEdit(); }
  if (!R.same) { $("grid-state").textContent = "The two sentences need the same number of letters, so that each letter has a counterpart. Pad the shorter one or change a word of the same length."; drawGrid(); return; }
  if (Math.abs(ra.lo - rb.lo) < 0.2) { $("grid-state").textContent = "The model answers the two sentences almost the same way, so there is no change to trace. Try another change."; drawGrid(); return; }
  await trace(my);
}

/** The share of the way from the sentence's answer to the changed sentence's answer that one copied cell gives. */
function cellShare(mode, s, q) {
  const key = `${mode}:${s}:${q}`;
  if (key in R.cells) return R.cells[key];
  const src = mode === "write" ? [R.ca.wr, R.cb.wr] : [R.ca.st, R.cb.st];
  const diff = Float32Array.from(src[1][s][q], (v, i) => v - src[0][s][q][i]);
  let v;
  if (mode === "slope") v = dotp(R.grad[s][q], Float32Array.from(R.cb.st[s][q], (b, i) => b - R.ca.st[s][q][i])) / (R.rb.lo - R.ra.lo);
  else if (norm(diff) === 0) v = 0;
  else { const r = run(R.pa, [{ site: s, pos: q, kind: OP.ADD, vec: diff }]); v = (r.lo - R.ra.lo) / (R.rb.lo - R.ra.lo); }
  return (R.cells[key] = v);
}
async function trace(my) {
  const mode = S.mode, T = R.pa.bytes.length, off = R.pa.off;
  if (mode === "slope") { for (let s = 0; s < NS; s++) for (let q = off; q < T; q++) cellShare(mode, s, q); drawGrid(); return; }
  const total = NS * (T - off); let n = 0, t0 = performance.now();
  for (let s = 0; s < NS; s++) {
    for (let q = off; q < T; q++) {
      cellShare(mode, s, q); n++;
      if (performance.now() - t0 > 40) { $("grid-state").textContent = `Tracing: ${n} of ${total} cells`; drawGrid(); await tick(); if (my !== job || mode !== S.mode) return; t0 = performance.now(); }
    }
  }
  R.done[mode] = 1; $("grid-state").textContent = mode === "state" ? reading() : ""; drawGrid();
}
/** One sentence that says what the finished grid shows, when it shows the common shape; nothing otherwise. */
function reading() {
  const off = R.pa.off, T = R.pa.bytes.length, last = T - 1;
  const at = (s, q) => R.cells[`state:${s}:${q}`] ?? 0;
  let arrive = -1;
  for (let s = 0; s < NS; s++) if (at(s, last) > 0.5) { arrive = s; break; }
  if (arrive < 1) return "";
  let best = off;
  for (let q = off; q < last; q++) if (at(arrive - 1, q) > at(arrive - 1, best)) best = q;
  if (at(arrive - 1, best) < 0.3) return "";
  const ch = R.pa.bytes[best], glyph = ch === 32 ? "the space" : `“${String.fromCharCode(ch)}”`;
  return `Read it like this: for ${arrive} steps the change waits at ${glyph}. At step ${arrive + 1} (${STEP_NAMES[arrive]}) it arrives where the answer is written.`;
}

// ---------------------------------------------------------------- the grid (holon-draw)
const G = { left: 96, top: 30, ch: 22, cw: 22, pad: 8 };
const cssVar = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
function rgb(hex) { const n = parseInt(hex.replace("#", ""), 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; }
function mix(a, b, t) { const x = rgb(a), y = rgb(b); return `rgba(${x.map((v, i) => Math.round(v + (y[i] - v) * t)).join(",")},1)`; }
function drawGrid() {
  const canvas = $("grid"), dpr = window.devicePixelRatio || 1;
  const C = { bg: cssVar("--card"), fg: cssVar("--fg"), muted: cssVar("--muted"), rule: cssVar("--rule"), x: cssVar("--x"), y: cssVar("--y"), accent: cssVar("--accent") };
  const ncols = R ? R.pa.bytes.length - R.pa.off : 0;
  const cssW = canvas.parentElement.clientWidth - 2 * 18;
  G.cw = Math.max(9, Math.min(24, (cssW - G.left - G.pad) / Math.max(1, ncols)));
  const cssH = R ? G.top + NS * G.ch + G.pad : 12;
  canvas.style.height = cssH + "px";
  canvas.width = Math.round(cssW * dpr); canvas.height = Math.round(cssH * dpr);
  if (!stage) {
    const c0 = rgb(C.bg);
    stage = createStage(canvas, { dpr, clear: [c0[0] / 255, c0[1] / 255, c0[2] / 255, 1], styles: [
      { px: 11, weight: "", family: "ui-sans-serif, system-ui, sans-serif" }, { px: 11, weight: "bold ", family: "ui-sans-serif, system-ui, sans-serif" },
      { px: 13, weight: "", family: "ui-monospace, Menlo, monospace" }, { px: 13, weight: "bold ", family: "ui-monospace, Menlo, monospace" }] });
  }
  stage.setDpr(dpr); stage.begin();
  if (R) {
    const off = R.pa.off, T = R.pa.bytes.length, nA = enc(S.a).length;
    for (let q = off; q < T; q++) {
      const ch = R.pa.bytes[q], cx = G.left + (q - off + 0.5) * G.cw;
      const changed = R.same && R.pb.bytes[q] !== ch, tail = q - off >= nA;
      const glyph = ch === 32 ? "␣" : ch < 32 || ch > 126 ? "·" : String.fromCharCode(ch);
      stage.text(glyph, changed ? 8 : 7, cx, G.top - 13, changed ? C.x : tail ? C.muted : C.fg, "center", "middle");
      if (changed) stage.rect(cx - G.cw / 2 + 2, G.top - 4, G.cw - 4, 2, C.x);
    }
    const marks = new Set((hsl?.thing.reads || []).flatMap((r) => r.readers.map((x) => x.at)).filter(Boolean));
    for (let s = 0; s < NS; s++) {
      const y = G.top + s * G.ch;
      stage.text(STEP_NAMES[s], S.sel && S.sel.s === s ? 6 : 5, G.left - 14, y + G.ch / 2, S.sel && S.sel.s === s ? C.fg : C.muted, "right", "middle");
      if (marks.has(s + 1)) stage.disc(G.left - 7, y + G.ch / 2, 2.5, C.accent);
      for (let q = off; q < T; q++) {
        const x = G.left + (q - off) * G.cw, v = R.cells[`${S.mode}:${s}:${q}`];
        const zero = mix(C.bg, C.rule, 0.5).replace("rgba(", "").replace(",1)", "").split(",").map(Number);
        const hex = "#" + zero.map((n) => n.toString(16).padStart(2, "0")).join("");
        let col = C.bg;
        if (v !== undefined) col = v >= 0 ? mix(hex, C.x, Math.min(1, v)) : mix(hex, C.y, Math.min(1, -v));
        stage.rect(x + 1, y + 1, G.cw - 2, G.ch - 2, col, 3);
        if (v === undefined) stage.strokeRoundRect(x + 1, y + 1, G.cw - 2, G.ch - 2, 3, 1, C.rule);
      }
    }
    if (S.sel) stage.strokeRoundRect(G.left + (S.sel.q - R.pa.off) * G.cw, G.top + S.sel.s * G.ch, G.cw, G.ch, 4, 2, C.fg);
  }
  stage.end(canvas.width, canvas.height);
  $("grid-note").textContent = R && R.same ? "● a step with a tested prediction about it" : "";
}
function gridClick(ev) {
  if (!R || !R.same) return;
  const r = $("grid").getBoundingClientRect(), x = ev.clientX - r.left, y = ev.clientY - r.top;
  const c = Math.floor((x - G.left) / G.cw), s = Math.floor((y - G.top) / G.ch);
  if (c < 0 || s < 0 || s >= NS || c >= R.pa.bytes.length - R.pa.off) return;
  S.sel = { s, q: c + R.pa.off };
  drawGrid(); renderSheet();
}

// ---------------------------------------------------------------- one cell
function renderSheet() {
  const box = $("sheet"); box.textContent = "";
  if (!R || !S.sel) { box.append(el("div", { class: "state", "data-b": "StateBlock" }, "Nothing picked yet.")); return; }
  const { s, q } = S.sel, ch = R.pa.bytes[q], glyph = ch === 32 ? "space" : `“${String.fromCharCode(ch)}”`;
  const g = R.grad[s][q], gn = norm(g), toY = Float32Array.from(g, (v) => -v / (gn || 1));
  const stn = norm(R.ca.st[s][q]);
  const diff = Float32Array.from(R.cb.st[s][q], (b, i) => b - R.ca.st[s][q][i]), dn = norm(diff);
  box.append(el("p", { class: "ui", style: "margin:0 0 .4rem" }, el("b", {}, `Step ${s + 1}, ${STEP_NAMES[s]}`), `, at the letter ${glyph}`,
    el("span", { class: "tag", title: "the name of this write in the model" }, STEP_TECH[s])));
  const row = (title, small, ...body) => el("div", { class: "row", "data-b": "ItemRow" }, el("div", { class: "t" }, title, el("small", {}, small)), el("div", {}, ...body));
  box.append(row("As it is", "nothing changed", balance(R.ra.share, S.x, S.y)));
  if (dn > 0) {
    const v = cellShare("state", s, q), r = run(R.pa, [{ site: s, pos: q, kind: OP.ADD, vec: diff }]);
    box.append(row("Copy it in", "this cell from the changed sentence", balance(r.share, S.x, S.y, R.ra.share),
      el("div", { class: "goes" }, `${Math.round(Math.max(-9.99, Math.min(9.99, v)) * 100)}% of the way to the changed sentence's answer.`)));
  }
  const z = run(R.pa, [{ site: s, pos: q, kind: OP.ZERO }]);
  box.append(row("Take it away", "what this step wrote here", balance(z.share, S.x, S.y, R.ra.share)));
  if (gn > 0) {
    const pb = el("div"), ps = el("input", { type: "range", min: "-100", max: "100", value: "0", step: "1", "aria-label": "push" }), pl = el("div", { class: "goes" });
    const push = () => {
      const a = (ps.value / 100) * stn, r = run(R.pa, [{ site: s, pos: q, kind: OP.ADD, vec: toY, alpha: a }]);
      pb.textContent = ""; pb.append(balance(r.share, S.x, S.y, R.ra.share));
      pl.textContent = `A push of ${Math.abs(ps.value)}% of the state's size ${ps.value < 0 ? "toward" : ps.value > 0 ? "toward" : ""} ${ps.value < 0 ? S.x.trim() : ps.value > 0 ? S.y.trim() : "(none)"}.`;
    };
    ps.addEventListener("input", push); push();
    box.append(row("Push", "along the direction that changes the answer most", ps, pb, pl));
    const kb = el("div"), ks = el("input", { type: "range", min: "0", max: "100", value: "100", step: "1", "aria-label": "keep" }), kl = el("div", { class: "goes" });
    const keep = () => {
      const e = ks.value / 100, r = run(R.pa, [{ site: s, pos: q, kind: OP.READ, vec: toY, alpha: e }]);
      kb.textContent = ""; kb.append(balance(r.share, S.x, S.y, R.ra.share));
      kl.textContent = `That direction kept whole; ${ks.value}% kept of everything else here.`;
    };
    ks.addEventListener("input", keep); keep();
    const t = el("div", { class: "t" }, "Keep only one direction", el("span", { class: "tag", title: "Predictions about this were recorded before it was run. It has not been tested." }, "untested"), el("small", {}, "damp everything else in this cell"));
    box.append(el("div", { class: "row", "data-b": "ItemRow" }, t, el("div", {}, ks, kb, kl)));
    if (dn > 0) {
      const ang = Math.acos(Math.max(-1, Math.min(1, Math.abs(dotp(toY, diff)) / dn))) * 180 / Math.PI;
      box.append(el("p", { class: "goes", style: "margin-top:.7rem" },
        `Here, the direction that changes the answer most and the difference between the two sentences are ${ang.toFixed(0)}° apart (90° is unrelated). What tells two sentences apart need not be what moves the answer.`));
    }
  }
}

// ---------------------------------------------------------------- the weights
const TIED = [0, TENSORS.length - 1];
const GROUPS = {
  all: { label: "all of them", ids: TENSORS.map((_, i) => i) },
  table: { label: "the letter table only", ids: TIED },
  late: { label: "the last two rewrite steps", ids: [2 + 8 * 4 + 6, 2 + 8 * 4 + 7, 2 + 8 * 5 + 6, 2 + 8 * 5 + 7] },
};
function editGrads() {
  const key = [S.a, S.x, S.y].join("\u0000");
  if (edit.grads && edit.key === key) return edit.grads;
  eng.reset(); // the direction is taken on the published weights
  const p = prep(S.a, S.x, S.y); run(p);
  eng.backward([[p.bytes.length - 1, p.ya, 1], [p.bytes.length - 1, p.xa, -1]]);
  const g = TENSORS.map((_, id) => Float32Array.from(eng.grad(id)));
  const tied = Float32Array.from(g[TIED[0]], (v, i) => v + g[TIED[1]][i]); // one table, used twice
  g[TIED[0]] = tied; g[TIED[1]] = tied;
  edit.grads = g; edit.key = key;
  return g;
}
function applyEdit() {
  eng.reset();
  if (edit.pct === 0) return 0;
  const g = editGrads(), ids = GROUPS[edit.which].ids;
  let w2 = 0, g2 = 0;
  for (const id of ids) { if (id === TIED[1] && ids.includes(TIED[0])) continue; const w = eng.original(id); for (let i = 0; i < w.length; i++) { w2 += w[i] * w[i]; g2 += g[id][i] * g[id][i]; } }
  const k = (edit.pct / 100) * Math.sqrt(w2) / Math.sqrt(g2 || 1);
  for (const id of ids) { const w = eng.weight(id), o = eng.original(id), gi = g[id]; for (let i = 0; i < w.length; i++) w[i] = o[i] + k * gi[i]; }
  eng.sync();
  return k;
}
function renderEdit() {
  const box = $("edit"); box.textContent = "";
  if (!R) { box.append(el("div", { class: "state", "data-b": "StateBlock" }, "Set a scenario first.")); return; }
  const before = [[S.b, S.x, S.y], ...PRESETS.filter((p) => p.id !== S.preset || p.a !== S.a).flatMap((p) => [[p.a, p.x, p.y], [p.b, p.x, p.y]])]
    .map(([t, x, y]) => ({ t, x, y, p: prep(t, x, y) })).map((w) => ({ ...w, base: run(w.p).share }));
  const mine = el("div"), watch = el("div", { class: "watch" }), sizeL = el("div", { class: "goes" });
  const slider = el("input", { type: "range", min: "0", max: "100", value: "0", step: "1", "aria-label": "size of the change" });
  const seg = el("div", { class: "seg", "data-b": "Choice" }, ...Object.entries(GROUPS).map(([k, g]) =>
    el("button", { "aria-pressed": String(k === edit.which), onclick: (ev) => { edit.which = k; seg.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b === ev.currentTarget))); show(); } }, g.label)));
  const show = () => {
    edit.pct = (slider.value / 100) ** 2 * 2; // 0 to 2% of the weights' size, finer near 0
    applyEdit();
    const a = run(R.pa);
    mine.textContent = ""; mine.append(balance(a.share, S.x, S.y, edit.base));
    sizeL.textContent = edit.pct === 0 ? "No change: the published weights." : `The weights moved by ${edit.pct < 0.1 ? edit.pct.toFixed(3) : edit.pct.toFixed(2)}% of their own size.`;
    watch.textContent = "";
    for (const w of before) watch.append(el("div", { class: "w" }, el("span", { title: w.t }, w.t), balance(run(w.p).share, w.x, w.y, w.base)));
  };
  slider.addEventListener("input", show);
  box.append(
    el("div", { class: "row", "data-b": "ItemRow" }, el("div", { class: "t" }, "Which numbers", el("small", {}, "may move")), seg),
    el("div", { class: "row", "data-b": "ItemRow" }, el("div", { class: "t" }, `Toward “${S.y.trim()}”`, el("small", {}, "for the sentence")), el("div", {}, slider, mine, sizeL)),
    el("div", { class: "row", "data-b": "ItemRow" }, el("div", { class: "t" }, "What else moved", el("small", {}, "other sentences; the thin mark is before")), watch),
    el("p", { class: "goes", style: "margin-top:.6rem" }, el("button", { onclick: () => compute(true) }, "Trace again with these weights"), " Sections 2 and 3 then run on the changed model. Pick a scenario again for the published one."));
  show();
}

// ---------------------------------------------------------------- the record (HSL stakes)
function renderRecord() {
  const box = $("record"); box.textContent = "";
  for (const st of hsl.stakes) {
    const lines = [...new Set(st.branches.map((b) => b.line || b.id))];
    const sum = el("summary", {}, el("span", { class: "nm" }, st.name));
    const ul = el("ul");
    for (const ln of lines) {
      const fired = st.branches.find((b) => (b.line || b.id) === ln && st.fired.includes(b.id));
      const out = fired ? fired.id.split(".").pop() : "none";
      sum.append(el("span", { class: `dot ${out}`, title: fired ? fired.says : "not scored" }, ln.toUpperCase().replace("PASS", "✓").replace("_", "-")));
      const first = st.branches.find((b) => (b.line || b.id) === ln);
      ul.append(el("li", {}, el("b", {}, `${ln.toUpperCase()}: `), fired ? `${out}. ${fired.says}.` : `not scored. Staked: ${first.says}.`));
    }
    const links = el("p", {}, el("a", { href: st.stake }, "the prediction as frozen"), " · ");
    if (st.result) links.append(el("a", { href: st.result }, "the result"), " · ");
    links.append(el("a", { href: st.statement }, "the checked statement"));
    box.append(el("details", { "data-b": "Document" }, sum, el("p", {}, st.plain), ul, links));
  }
}

// ---------------------------------------------------------------- start
function setPreset(p) {
  S.preset = p.id; Object.assign(S, { a: p.a, b: p.b, x: p.x, y: p.y });
  $("fa").value = p.a; $("fb").value = p.b; $("fx").value = p.x; $("fy").value = p.y;
  document.querySelectorAll("#presets button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.id === p.id)));
  edit.grads = null; compute();
}
let typing = 0;
function typed() {
  clearTimeout(typing);
  typing = setTimeout(() => {
    Object.assign(S, { a: $("fa").value, b: $("fb").value, x: $("fx").value, y: $("fy").value, preset: "" });
    document.querySelectorAll("#presets button").forEach((b) => b.setAttribute("aria-pressed", "false"));
    edit.grads = null; if (eng) { eng.reset(); compute(); }
  }, 350);
}
async function fetchBytes(url, onProgress) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  const total = Number(r.headers.get("content-length")) || 0;
  if (!r.body || !total) return await r.arrayBuffer();
  const reader = r.body.getReader(), parts = []; let got = 0;
  for (;;) { const { done, value } = await reader.read(); if (done) break; parts.push(value); got += value.length; onProgress(got / total); }
  const out = new Uint8Array(got); let o = 0; for (const p of parts) { out.set(p, o); o += p.length; }
  return out.buffer;
}
async function start() {
  const status = $("status");
  PRESETS.forEach((p) => $("presets").append(el("button", { "data-id": p.id, "aria-pressed": "false", onclick: () => eng && setPreset(p) }, p.label)));
  ["fa", "fb", "fx", "fy"].forEach((id) => $(id).addEventListener("input", typed));
  $("grid").addEventListener("click", gridClick);
  document.querySelectorAll("#modes button").forEach((b) => b.addEventListener("click", () => {
    S.mode = b.dataset.mode;
    document.querySelectorAll("#modes button").forEach((o) => o.setAttribute("aria-pressed", String(o === b)));
    if (R && R.same && Math.abs(R.ra.lo - R.rb.lo) >= 0.2) { if (S.mode === "slope" || !R.done[S.mode]) { $("grid-state").textContent = ""; trace(job); } else { $("grid-state").textContent = S.mode === "state" ? reading() : ""; drawGrid(); } }
  }));
  window.addEventListener("resize", drawGrid);
  try {
    const here = new URL(".", import.meta.url);
    hsl = await (await fetch(new URL("hsl.json", here))).json();
    renderRecord();
    $("method-box").textContent = "";
    globalThis.kindscopeMethod = renderMethod($("method-box"), hsl, { el });
    fetch(new URL("read1.json", here)).then((r) => (r.ok ? r.json() : null)).then((d) => {
      if (!d) return;
      $("read1").textContent = "";
      globalThis.kindscopeRead1 = renderRead1($("read1"), d, { el, cssVar, createStage });
    }).catch(() => {});
    fetch(new URL("fold2.json", here)).then((r) => (r.ok ? r.json() : null)).then((d) => {
      if (!d) return;
      $("fold2").textContent = "";
      globalThis.kindscopeFold = renderFold($("fold2"), d, { el, cssVar, createStage });
    }).catch(() => {});
    const [wasm, model] = await Promise.all([fetchBytes(new URL("engine.wasm", here), () => {}),
      fetchBytes(new URL("model.safetensors", here), (f) => { status.textContent = `Loading the model: ${Math.round(f * 100)}%`; })]);
    let checked = "";
    if (globalThis.crypto?.subtle) {
      const h = Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", model)), (b) => b.toString(16).padStart(2, "0")).join("");
      if (h !== hsl.files["model.safetensors"]) throw new Error("the model file is not the published one");
      checked = " Its hash matches the published file.";
    }
    eng = await createEngine(wasm, model);
    status.textContent = ""; status.append(el("b", {}, "Running in this page."), ` 2.76 million numbers, on your processor.${checked}`);
    globalThis.kindscope = { eng, S, get R() { return R; }, setPreset, PRESETS };
    setPreset(PRESETS[0]);
  } catch (e) {
    status.className = "status state err"; status.textContent = `The model could not be started here: ${e.message}`;
  }
}
start();
