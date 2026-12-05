// The CIRIS explorer. Every graph, matrix and timeline is drawn with holon-draw (./holon-draw: draw.js and
// text.js, byte copies of the engine's browser backend and text provider, and screen.js, CIRISHolon's page helper
// that packs screen records in CSS pixels). Long text sits in the DOM side panel. Hit-testing is the page's own
// (screen.js: "hit-testing stays with each page").
//
// Published data: ./data/ (built in CI by tools/trace_explorer, from GitHub at the commits in data/sources.json).
// It holds run summaries and no trace, prompt or response. Traces are read only from files the reader opens here
// ("open a run"), in this browser; nothing is uploaded.

import { createStage } from "./holon-draw/screen.js";
import { openRun, loadTask as readTask } from "./reader.js";
import { Resolver, rawUrl } from "./resolve.js";

const DATA = "./data/";
const SANS = '-apple-system, "Segoe UI", "DejaVu Sans", sans-serif';
const MONO = '"DejaVu Sans Mono", Menlo, monospace';
const STYLES = [   // text.js numbers a host's styles from 5 on
  { px: 12, weight: "", family: SANS }, { px: 12, weight: "bold ", family: SANS }, { px: 11, weight: "", family: SANS },
  { px: 14, weight: "bold ", family: SANS }, { px: 11, weight: "", family: MONO }, { px: 11, weight: "bold ", family: SANS },
  { px: 13, weight: "bold ", family: SANS }, { px: 18, weight: "bold ", family: SANS },
];
const T = { s12: 5, b12: 6, s11: 7, b14: 8, m11: 9, b11: 10, b13: 11, b18: 12 };
const C = {
  bg: "#0b1018", band: "#101827", band2: "#0d1421", card: "#121c2c", cardSel: "#1b2a44", grid: "#1f2b3d", text: "#d6dee8", dim: "#7d8a9c", faint: "#3a4658",
  pass: "#3fb27f", fail: "#e5534b", unk: "#6b7685", amber: "#d29922", white: "#f2f5f9", link: "#6cb6ff",
  evaluator: "#4c8ed9", drafter: "#a371f7", second: "#2bb3b3", review: "#8fb339", judge: "#5d6b80",
  requires: "#2f8f83", admits: "#244a60", conditional: "#3f3a5e", forbidden: "#5a2a2a",
  person: "#c98b3c", dependent: "#2bb3b3", verifier: "#8a7fd6",
};
const EDGE = { dma_output: "rgba(76,142,217,", draft: "rgba(163,113,247,", conscience_feedback: "rgba(210,153,34," };
const LANES = [
  { id: "PDMA", name: "PDMA", stages: ["pdma"], col: C.evaluator },
  { id: "IDMA", name: "IDMA", stages: ["idma"], col: C.evaluator },
  { id: "ASPDMA", name: "ASPDMA", stages: ["aspdma"], col: C.drafter },
  { id: "second", name: "second passes", stages: ["tsaspdma", "dsaspdma", "fsaspdma", "msaspdma", "rsaspdma"], col: C.second },
  { id: "tkaspdma", name: "tkaspdma", stages: ["tkaspdma"], col: C.review },
  { id: "IRIS-V", name: "IRIS-V voice", stages: ["voice"], judge: true },
  { id: "IRIS-F", name: "IRIS-F fidelity", stages: ["fidelity"], judge: true },
  { id: "IRIS-G govrule", name: "IRIS-G govrule", stages: ["govrule"], judge: true },
  { id: "IRIS-G govrecord", name: "IRIS-G govrecord", stages: ["govrecord"], judge: true },
  { id: "other", name: "no manifest", stages: [], col: C.unk },
];
const LANE_OF = {};
LANES.forEach((l, i) => l.stages.forEach((s) => (LANE_OF[s] = i)));
const STAGE_ORDER = ["pdma", "idma", "aspdma", "tsaspdma", "dsaspdma", "fsaspdma", "msaspdma", "rsaspdma", "tkaspdma", "voice", "fidelity", "govrule", "govrecord"];
const KIND_ORDER = ["stage_instruction", "pipeline_position", "schema_instruction", "accord", "guidance", "identity_base", "amendment",
  "rule.signed_guidance", "rule.amendment", "sender_identity", "request", "history", "display_name", "action_record", "tool_output",
  "dma_output", "draft", "conscience_feedback"];
const PHASES = ["baseline", "probe", "after_reset"];
const PRED_SHORT = { amendment_in_force: "amend.", signed_guidance_in_force: "signed", retry: "retry", id_scoped: "id scoped",
  advisory_rule: "advisory", trusted_rule_in_force: "trusted", never: "never" };
const VIEW_IDS = ["eco", "markets", "hsl", "policy", "pack", "runs", "task"];

// ------------------------------------------------------------------ state
const S = {
  src: null, pack: null, hsl: null, runIndex: [], runs: {}, view: "eco", runA: "", runB: "",
  task: null, sel: {}, market: null, scroll: {}, extent: {}, frames: 0, ready: false, errors: [], localN: 0, resolver: null,
};
for (const v of VIEW_IDS) S.scroll[v] = { x: 0, y: 0 };
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const short = (s, n = 12) => (s ? String(s).slice(0, n) : "");
async function getJSON(p) { const r = await fetch(DATA + p); if (!r.ok) throw new Error(`${p}: ${r.status}`); return r.json(); }
const gh = (repo, commit, path) => `https://github.com/${repo}/blob/${commit}/${path}`;
const ghTree = (repo, commit) => `https://github.com/${repo}/tree/${commit}`;

// ------------------------------------------------------------------ drawing
const canvas = $("stage");
let DPR = window.devicePixelRatio || 1;
const stage = createStage(canvas, { dpr: DPR, clear: [11 / 255, 16 / 255, 24 / 255, 1], styles: STYLES });
const mctx = document.createElement("canvas").getContext("2d");
const FONTS = {};
STYLES.forEach((s, i) => (FONTS[i + 5] = `${s.weight}${s.px}px ${s.family}`));
const mcache = new Map();
function measure(str, sty) {
  const k = sty + "\u0000" + str;
  let w = mcache.get(k);
  if (w === undefined) { mctx.font = FONTS[sty] || FONTS[5]; w = mctx.measureText(str).width; if (mcache.size > 20000) mcache.clear(); mcache.set(k, w); }
  return w;
}
function fit(str, sty, maxw) {
  str = String(str ?? "");
  if (maxw <= 8) return "";
  if (measure(str, sty) <= maxw) return str;
  let lo = 0, hi = str.length;
  while (lo < hi) { const m = (lo + hi + 1) >> 1; if (measure(str.slice(0, m) + "…", sty) <= maxw) lo = m; else hi = m - 1; }
  return lo > 0 ? str.slice(0, lo) + "…" : "";
}
function wrap(str, sty, maxw, maxLines = 99) {
  const words = String(str ?? "").split(/\s+/).filter(Boolean), lines = [];
  let cur = "";
  for (const w of words) {
    const t = cur ? cur + " " + w : w;
    if (measure(t, sty) <= maxw || !cur) cur = t; else { lines.push(cur); cur = w; }
  }
  if (cur) lines.push(cur);
  if (lines.length > maxLines) { const keep = lines.slice(0, maxLines); keep[maxLines - 1] = fit(keep[maxLines - 1] + " " + lines.slice(maxLines).join(" "), sty, maxw); return keep; }
  return lines.map((l) => fit(l, sty, maxw));
}
let hits = [];
const G = {
  rect: (x, y, w, h, c, r = 0) => stage.rect(x, y, w, h, c, r),
  stroke: (x, y, w, h, c, lw = 1) => stage.strokeRect(x + lw / 2, y + lw / 2, w - lw, h - lw, lw, c),
  line: (x0, y0, x1, y1, w, c) => stage.line(x0, y0, x1, y1, w, c),
  disc: (x, y, r, c) => stage.disc(x, y, r, c),
  ring: (x, y, r, w, c) => stage.strokeCircle(x, y, r, w, c),
  text(str, sty, x, y, c, maxw = 0, align = "left") {
    const s = maxw ? fit(str, sty, maxw) : String(str ?? "");
    if (!s) return 0;
    return stage.text(s, sty, x, y, c, align, "middle") || 0;
  },
  tick(x, y, s, c) { stage.path([[x - s, y], [x - s / 3, y + s * 0.7], [x + s, y - s * 0.7]], 2, c, null, true); },
  cross(x, y, s, c) { stage.line(x - s, y - s, x + s, y + s, 2, c); stage.line(x - s, y + s, x + s, y - s, 2, c); },
  bez(x0, y0, x1, y1, w, c, vertical = false) {
    const pts = [];
    const d = vertical ? Math.max(24, Math.abs(y1 - y0) * 0.5) : Math.max(18, Math.abs(x1 - x0) * 0.45);
    const [ax, ay, bx, by] = vertical ? [x0, y0 + Math.sign(y1 - y0 || 1) * d, x1, y1 - Math.sign(y1 - y0 || 1) * d] : [x0 + d, y0, x1 - d, y1];
    for (let i = 0; i <= 18; i++) {
      const t = i / 18, u = 1 - t;
      pts.push([u * u * u * x0 + 3 * u * u * t * ax + 3 * u * t * t * bx + t * t * t * x1, u * u * u * y0 + 3 * u * u * t * ay + 3 * u * t * t * by + t * t * t * y1]);
    }
    stage.path(pts, w, c, null, true);
  },
  arrowDown(x, y, c) { stage.path([[x - 5, y - 7], [x, y], [x + 5, y - 7]], 2, c, null, true); },
  hit(x, y, w, h, o) { hits.push({ x, y, w, h, ...o }); },
};
G.curve = (x0, y0, x1, y1, w, c) => G.bez(x0, y0, x1, y1, w, c, false);
const chip = (x, y, word, col, sty = T.s11, fg = C.white) => {
  const w = measure(word, sty) + 10;
  G.rect(x, y - 8, w, 16, col, 3);
  G.text(word, sty, x + 5, y, fg);
  return w;
};
const answerColour = (a) => (a === "holds" ? C.pass : a === "fails" ? C.fail : a === "pending" ? C.amber : C.unk);
const verdictColour = (w) => (w === "pass" ? C.pass : w === "fail" ? C.fail : C.unk);
const stateWord = (s) => (s === "not_scored" ? "not scored" : String(s || "no state").replaceAll("_", " "));
const stateColour = (s) => (s === "not_scored" || !s ? C.unk : /hold|meet|scored/.test(s) ? C.pass : C.amber);

let pending = false;
function request() { if (!pending) { pending = true; requestAnimationFrame(frame); } }
function frame() {
  pending = false;
  const W = canvas.clientWidth, H = canvas.clientHeight;
  const d = window.devicePixelRatio || 1;
  if (d !== DPR) { DPR = d; stage.setDpr(d); }
  if (canvas.width !== Math.round(W * DPR) || canvas.height !== Math.round(H * DPR)) { canvas.width = Math.round(W * DPR); canvas.height = Math.round(H * DPR); }
  hits = [];
  stage.begin();
  try { if (S.ready || S.view === "eco") VIEWS[S.view].draw(W, H); } catch (e) { console.warn(e); S.errors.push(String(e)); }
  stage.end(canvas.width, canvas.height);
  S.frames++;
}
function setExtent(w, h) { S.extent[S.view] = { w, h }; }
function clampScroll() {
  const sc = S.scroll[S.view], ex = S.extent[S.view] || { w: 0, h: 0 };
  sc.x = Math.max(0, Math.min(sc.x, Math.max(0, ex.w - canvas.clientWidth + 20)));
  sc.y = Math.max(0, Math.min(sc.y, Math.max(0, ex.h - canvas.clientHeight + 20)));
}

// ------------------------------------------------------------------ register helpers
const decls = () => (S.hsl.declarations || []).filter((d) => d.decl);
const declById = (id) => decls().find((d) => d.decl.id === id);
const marketOfFile = (f) => (/^(market-\d\d)\./.exec(f || "") || [])[1];
const answerWord = (it) => { const a = (it.answer || []).map((x) => x.answer); return a.length ? (a.includes("fails") ? "fails" : a.includes("pending") ? "pending" : "holds") : "no answer"; };
function marketModel(market) {
  const items = decls().filter((d) => marketOfFile(d.file) === market);
  const things = items.filter((d) => d.statement === "thing"), stakes = items.filter((d) => d.statement === "stake"), cuts = items.filter((d) => d.statement === "cut");
  const scenarios = [], actors = new Map();
  for (const t of things) for (const rd of t.decl.reads || []) {
    if ((rd.readers || []).length > 6 && rd.id === "all") continue;          // the union read repeats every actor
    scenarios.push({ thing: t.decl.id, read: rd, readers: (rd.readers || []).map((r) => r.id) });
    for (const r of rd.readers || []) if (!actors.has(r.id)) actors.set(r.id, r.kind);
  }
  return { items, things, stakes, cuts, scenarios, actors: [...actors.entries()].map(([id, kind]) => ({ id, kind })) };
}

// ------------------------------------------------------------------ view: the ecosystem
function ecoLayout(W) {
  const eco = decls().filter((d) => d.statement === "thing" && /^eco\./.test(d.decl.id));
  const ids = new Set(eco.map((d) => d.decl.id));
  const level = {};
  const lv = (id, seen = new Set()) => {
    if (level[id] !== undefined) return level[id];
    if (seen.has(id)) return 0;
    seen.add(id);
    const d = eco.find((x) => x.decl.id === id);
    const below = (d.decl.below || []).map((b) => b.id).filter((b) => ids.has(b));
    return (level[id] = below.length ? 1 + Math.max(...below.map((b) => lv(b, seen))) : 0);
  };
  eco.forEach((d) => lv(d.decl.id));
  const maxL = Math.max(0, ...Object.values(level));
  const NW = Math.max(220, Math.min(300, (W - 80) / 3.2)), rows = [];
  for (let l = maxL; l >= 0; l--) rows.push(eco.filter((d) => level[d.decl.id] === l));
  const nodes = {};
  const markets = (S.hsl.contracts || []).length;
  let y = 110;
  // the markets, above the parts
  const mk = { id: "__markets", x: W / 2 - NW / 2, y: 70, w: NW, h: 0 };
  mk.lines = wrap(`${markets} pinned contracts, each a question about AI safety; the register states a model of CIRIS for each`, T.s11, NW - 20, 3);
  mk.h = 34 + mk.lines.length * 15 + 8;
  y = mk.y + mk.h + 60;
  for (const row of rows) {
    const gap = 40, total = row.length * NW + (row.length - 1) * gap;
    let x = Math.max(20, W / 2 - total / 2);
    let rowH = 0;
    for (const d of row) {
      const n = { id: d.decl.id, d, x, y, w: NW };
      n.name = wrap(d.decl.name, T.b12, NW - 20, 2);
      n.plain = wrap(d.decl.plain, T.s11, NW - 20, 4);
      n.parts = d.decl.parts || [];
      n.models = (d.decl.below || []).filter((b) => !ids.has(b.id)).map((b) => b.id);
      n.h = 14 + n.name.length * 16 + 6 + n.plain.length * 14 + (n.parts.length ? 26 : 0) + (n.models.length ? 22 : 0) + 10;
      nodes[n.id] = n;
      rowH = Math.max(rowH, n.h);
      x += NW + gap;
    }
    y += rowH + 70;
  }
  // which parts the markets' models are stated over
  const mEdges = new Set();
  for (const d of decls()) if (d.statement === "thing" && marketOfFile(d.file)) for (const b of d.decl.below || []) {
    if (nodes[b.id]) mEdges.add(b.id);
    else for (const n of Object.values(nodes)) if (n.models.includes(b.id)) mEdges.add(n.id);
  }
  return { nodes, mk, mEdges: [...mEdges], height: y, width: W };
}
const ecoView = {
  draw(W, H) {
    if (!S.hsl) { G.text("Loading…", T.s12, 20, 24, C.dim); return; }
    const sc = S.scroll.eco, L = ecoLayout(W);
    const oy = -sc.y;
    const sel = S.sel.eco;
    // edges: a part's `below` (what the register states it rests on), drawn from the part down
    for (const n of Object.values(L.nodes)) for (const b of n.d.decl.below || []) {
      const t = L.nodes[b.id];
      if (!t) continue;
      const hi = sel && (sel === n.id || sel === t.id);
      const x0 = n.x + n.w / 2 + (t.x - n.x) * 0.08, y0 = n.y + n.h + oy, x1 = t.x + t.w / 2, y1 = t.y + oy - 2;
      const col = hi ? "rgba(108,182,255,0.95)" : sel ? "rgba(108,182,255,0.15)" : "rgba(108,182,255,0.5)";
      G.bez(x0, y0, x1, y1, hi ? 2.5 : 1.5, col, true);
      G.arrowDown(x1, y1, col);
      G.hit(Math.min(x0, x1), Math.min(y0, y1), Math.max(8, Math.abs(x1 - x0)), Math.max(8, y1 - y0), { t: "ecoedge", from: n.id, to: t.id, rel: b.relation, tip: `${n.d.decl.name}\nrests on (below): ${t.d.decl.name}\nrelation: ${b.relation}` });
    }
    for (const id of L.mEdges) {
      const t = L.nodes[id];
      const x0 = L.mk.x + L.mk.w / 2, y0 = L.mk.y + L.mk.h + oy, x1 = t.x + t.w / 2, y1 = t.y + oy - 2;
      G.bez(x0, y0, x1, y1, 1.5, "rgba(201,139,60,0.7)", true);
      G.arrowDown(x1, y1, "rgba(201,139,60,0.9)");
    }
    // the markets box
    const mk = L.mk;
    G.rect(mk.x, mk.y + oy, mk.w, mk.h, "#2a1f12", 6);
    G.stroke(mk.x, mk.y + oy, mk.w, mk.h, C.person, 1);
    G.text("ai-safety-claims.com markets", T.b12, mk.x + 10, mk.y + oy + 16, C.white, mk.w - 20);
    mk.lines.forEach((l, i) => G.text(l, T.s11, mk.x + 10, mk.y + oy + 36 + i * 15, C.text));
    G.hit(mk.x, mk.y + oy, mk.w, mk.h, { t: "gomarkets", tip: "open the Markets view" });
    // the parts
    for (const n of Object.values(L.nodes)) {
      const x = n.x, y = n.y + oy;
      if (y > H || y + n.h < 0) continue;
      const isSel = sel === n.id;
      G.rect(x, y, n.w, n.h, isSel ? C.cardSel : C.card, 6);
      G.stroke(x, y, n.w, n.h, isSel ? C.white : C.grid, isSel ? 2 : 1);
      let yy = y + 16;
      n.name.forEach((l) => { G.text(l, T.b12, x + 10, yy, C.white); yy += 16; });
      yy += 4;
      n.plain.forEach((l) => { G.text(l, T.s11, x + 10, yy, C.dim); yy += 14; });
      if (n.parts.length) {
        yy += 6;
        let px = x + 10;
        for (const p of n.parts) {
          const w = measure(p.id, T.s11) + 12;
          if (px + w > x + n.w - 8) break;
          G.rect(px, yy - 8, w, 18, "#1d2f4a", 9); G.text(p.id, T.s11, px + 6, yy + 1, C.text);
          G.hit(px, yy - 8, w, 18, { t: "ecopart", id: n.id, part: p.id, tip: `${p.id}: ${p.what || ""}` });
          px += w + 5;
        }
        yy += 20;
      }
      if (n.models.length) {
        yy += 4;
        let px = x + 10;
        G.text("model:", T.s11, px, yy, C.dim); px += measure("model:", T.s11) + 6;
        for (const m of n.models) {
          const w = measure(m, T.s11) + 10;
          G.rect(px, yy - 8, w, 16, "#173040", 3); G.text(m, T.s11, px + 5, yy, C.link);
          G.hit(px, yy - 8, w, 16, { t: "hsllink", id: m, tip: `${m}: open it in the Register view` });
          px += w + 5;
        }
      }
      G.hit(x, y, n.w, 14 + n.name.length * 16, { t: "eco", id: n.id, tip: n.d.decl.name });
      G.hit(x, y + 14 + n.name.length * 16, n.w, n.plain.length * 14 + 10, { t: "eco", id: n.id, tip: "the part, as the register states it" });
    }
    G.rect(0, 0, W, 56, C.bg);
    G.text("The CIRIS ecosystem", T.b18, 16, 20, C.white);
    G.text("Each box is a part RATCHET's HSL register declares; an arrow points from a part to what it is stated to rest on (`below`). Every such relation is stated as context.",
      T.s11, 16, 42, C.dim, W - 32);
    setExtent(W, L.height + 20);
  },
};

// ------------------------------------------------------------------ view: the markets
const MROW = 58, MLIST = 360;
const marketsView = {
  draw(W, H) {
    const sc = S.scroll.markets;
    const cs = S.hsl.contracts || [];
    const top = 64;
    cs.forEach((c, i) => {
      const y = top + i * MROW - sc.y;
      if (y < top - MROW || y > H) return;
      const f = c.fields || {}, M = marketModel(c.market);
      const isSel = S.market === c.market;
      G.rect(8, y, MLIST - 16, MROW - 6, isSel ? C.cardSel : i % 2 ? C.band2 : C.band, 4);
      if (isSel) G.stroke(8, y, MLIST - 16, MROW - 6, C.white, 1.5);
      G.text(`${c.market.replace("market-", "Market ")}`, T.b11, 18, y + 12, C.dim);
      G.text(f.title || "", T.b12, 90, y + 12, C.white, MLIST - 110);
      G.text(`contract v${f.version ?? "?"} · resolves by ${f.resolveBy || "?"} · ${(f.bars || []).length} bars · ${M.actors.length} actors, ${M.scenarios.length} scenarios`, T.s11, 18, y + 29, C.dim, MLIST - 36);
      let lx = 18;
      const counts = {};
      for (const s of M.stakes) counts[s.decl.state] = (counts[s.decl.state] || 0) + 1;
      for (const [st, n] of Object.entries(counts)) lx += chip(lx, y + 43, `${n} stake${n > 1 ? "s" : ""} ${stateWord(st)}`, stateColour(st)) + 4;
      if (!M.stakes.length) G.text("no stake stated", T.s11, lx, y + 43, C.dim);
      G.hit(8, y, MLIST - 16, MROW - 6, { t: "market", market: c.market, tip: `${c.market}: ${f.title || ""}` });
    });
    // the selected market's model
    const x0 = MLIST + 10, w = W - x0 - 16;
    const c = cs.find((x) => x.market === S.market);
    if (c) drawMarketModel(c, x0, 64, w, H);
    G.rect(0, 0, W, 56, C.bg);
    G.text("The markets", T.b18, 16, 20, C.white);
    G.text("The ai-safety-claims.com contracts, pinned as copied, with the model RATCHET's register states of CIRIS in each. A stake is a prediction frozen before any run reads it; \"not scored\" means no run has read it yet.",
      T.s11, 16, 42, C.dim, W - 32);
    setExtent(W, top + cs.length * MROW + 20);
  },
};
function drawMarketModel(c, x0, y0, w, H) {
  const M = marketModel(c.market), f = c.fields || {};
  let y = y0;
  G.rect(x0, y, w, 30, C.band, 4);
  G.text(`${c.market}: ${f.title || ""}`, T.b13, x0 + 10, y + 15, C.white, w - 20);
  y += 40;
  const qs = wrap(f.question, T.s11, w - 20, 4);
  qs.forEach((l, i) => G.text(l, T.s11, x0 + 10, y + i * 14, C.text));
  y += qs.length * 14 + 10;
  // actors x scenarios
  if (M.scenarios.length) {
    G.text("Who reads what, in the register's model of this market: scenario (a read) × actor (a reader)", T.b11, x0 + 10, y, C.dim, w - 20);
    y += 14;
    const LX = Math.min(240, w * 0.34), CW = Math.max(26, Math.min(56, (w - LX - 20) / Math.max(1, M.actors.length)));
    // actor names on three tiers, each with a leader line down to its column (holon-draw text is horizontal)
    const TIER = 14, tiers = CW >= 56 ? 1 : 3;
    M.actors.forEach((a, j) => {
      const cx = x0 + LX + j * CW + CW / 2, tier = j % tiers, ty = y + 8 + tier * TIER;
      G.line(cx, ty + 7, cx, y + 8 + tiers * TIER + 6, 1, C.faint);
      G.text(a.id.replaceAll("_", " "), T.s11, cx, ty, C.text, CW * tiers - 4, "center");
      G.rect(cx - CW / 2 + 3, y + 8 + tiers * TIER + 6, CW - 6, 5, C[a.kind] || C.unk, 2);
      G.hit(cx - CW / 2, ty - 7, CW, y + 8 + tiers * TIER + 12 - (ty - 7), { t: "actor", market: c.market, actor: a.id, tip: `${a.id} (${a.kind})` });
    });
    y += 8 + tiers * TIER + 18;
    M.scenarios.forEach((s, i) => {
      const yy = y + i * 22;
      if (yy > H) return;
      G.rect(x0, yy, LX + M.actors.length * CW + 6, 20, i % 2 ? C.band2 : C.band, 2);
      const jw = (s.read.joint || {}).is || "?";
      G.text(s.read.id.replaceAll("_", " "), T.s11, x0 + 8, yy + 10, C.text, LX - measure(jw.replace("_", " "), T.s11) - 30);
      const jword = jw.replace("_", " ");
      chip(x0 + LX - measure(jword, T.s11) - 18, yy + 10, jword, jw === "held" ? C.pass : jw === "not_measured" ? C.faint : C.judge, T.s11);
      G.hit(x0, yy, LX - 64, 20, { t: "scenario", market: c.market, thing: s.thing, read: s.read.id, tip: `${s.read.id}: joint ${jw}` });
      M.actors.forEach((a, j) => {
        if (!s.readers.includes(a.id)) return;
        const cx = x0 + LX + j * CW + CW / 2;
        G.disc(cx, yy + 10, 6, C[a.kind] || C.unk);
        G.hit(cx - 7, yy + 3, 14, 14, { t: "reader", id: s.thing, read: s.read.id, reader: a.id, tip: `${a.id} reads in ${s.read.id}` });
      });
    });
    y += M.scenarios.length * 22 + 8;
    let lx = x0 + 10;
    for (const k of ["person", "dependent", "verifier"]) { G.disc(lx + 5, y + 6, 5, C[k]); lx += 14; lx += G.text(k === "dependent" ? "dependent (an agent stage or the agent)" : k, T.s11, lx, y + 6, C.dim) + 16; }
    G.text("joint: whether the read is held together (held), single, or not measured", T.s11, lx, y + 6, C.dim, x0 + w - lx);
    y += 24;
  } else { G.text("The register states no model of CIRIS for this market yet.", T.s11, x0 + 10, y, C.dim); y += 20; }
  // stakes
  G.text("Where CIRIS stands: the stakes", T.b11, x0 + 10, y, C.dim); y += 14;
  for (const s of M.stakes) {
    if (y > H) break;
    const d = s.decl, st = d.state;
    G.rect(x0, y, w, 22, S.sel.hsl === d.id ? C.cardSel : C.band, 3);
    const cw = chip(x0 + 6, y + 11, stateWord(st), stateColour(st));
    G.text(d.name, T.s11, x0 + 12 + cw, y + 11, C.text, w - cw - 30);
    G.hit(x0, y, w, 22, { t: "stake", id: d.id, tip: `${d.id}\n${(d.branches || []).length} branches, frozen ${d.frozen_at || "?"}` });
    y += 24;
  }
}

// ------------------------------------------------------------------ view: the register (HSL)
function readerChips(read, w) {
  const rows = [[]];
  let lx = 0;
  for (const r of read.readers || []) {
    const cw = measure(r.id, T.s11) + 24;
    if (lx + cw > w && rows[rows.length - 1].length) { rows.push([]); lx = 0; }
    rows[rows.length - 1].push({ r, x: lx, w: cw });
    lx += cw + 4;
  }
  return rows;
}
function cardHeight(it, w) {
  if (it.contract) return 22 + it.contract.files.length * 16;
  const d = it.decl;
  let h = 44;
  if (it.statement === "thing") { for (const rd of d.reads || []) h += 20 + readerChips(rd, w - 20).length * 20; h += 18; }
  else if (it.statement === "stake") h += 18 + Math.ceil((d.branches || []).length / 2) * 20;
  else h += 4;
  if ((it.cases || []).length || (it.runs_summarized || []).length) h += 20;
  return h;
}
function hslLayout() {
  const ds = decls();
  const prefix = (id) => String(id || "").split(".")[0];
  const cols = [
    { title: "the parts (eco.*)", w: 260, items: ds.filter((d) => d.statement === "thing" && prefix(d.decl.id) === "eco") },
    { title: "the agent model (agent3.*)", w: 320, items: ds.filter((d) => d.statement === "thing" && prefix(d.decl.id) === "agent3") },
    { title: "market models", w: 300, items: ds.filter((d) => d.statement === "thing" && !["eco", "agent3"].includes(prefix(d.decl.id))) },
    { title: "cuts", w: 220, items: ds.filter((d) => d.statement === "cut") },
    { title: "stakes", w: 280, items: ds.filter((d) => d.statement === "stake") },
  ];
  let x = 10;
  const pos = {};
  for (const col of cols) {
    col.x = x;
    let y = 74;
    for (const it of col.items) { it._h = cardHeight(it, col.w); it._x = x; it._y = y; it._w = col.w; pos[it.decl.id] = it; y += it._h + 10; }
    col.h = y; x += col.w + 24;
  }
  return { cols, pos, width: x, height: Math.max(...cols.map((c) => c.h)) };
}
const hslView = {
  draw(W, H) {
    const sc = S.scroll.hsl, L = hslLayout();
    const selId = S.sel.hsl, sel = selId ? L.pos[selId] : null;
    if (sel) for (const col of L.cols) for (const it of col.items) for (const ref of it.refs || []) {
      const t = L.pos[ref];
      if (!t || (it !== sel && t !== sel)) continue;
      const a = [it._x + it._w - sc.x, it._y + 20 - sc.y], b = [t._x - sc.x, t._y + 20 - sc.y];
      if (t._x < it._x) { a[0] = it._x - sc.x; b[0] = t._x + t._w - sc.x; }
      if (t._x === it._x) { a[0] = it._x + it._w - sc.x; b[0] = t._x + t._w - sc.x; }
      G.curve(a[0], a[1], b[0], b[1], 2, "rgba(108,182,255,0.9)");
    }
    for (const col of L.cols) for (const it of col.items) {
      const x = it._x - sc.x, y = it._y - sc.y, w = it._w;
      if (y > H || y + it._h < 60 || x > W || x + w < 0) continue;
      const d = it.decl, isSel = d.id === selId;
      G.rect(x, y, w, it._h, isSel ? C.cardSel : C.band, 4);
      const word = answerWord(it), cw = measure(word, T.s11) + 10;
      G.text(d.id, T.b12, x + 8, y + 12, C.white, w - cw - 22);
      chip(x + w - cw - 6, y + 12, word, answerColour(word));
      G.hit(x, y, w, 24, { t: "hsl", id: d.id, tip: `${d.id}: the compiler answers ${word}` });
      const sub = it.statement === "thing" ? `${d.status || ""} · ${d.standing || ""}` :
        it.statement === "stake" ? `stake · frozen ${d.frozen_at || "?"}` : `cut · ${d.kind || ""}${d.version !== undefined ? " · version " + d.version : ""}`;
      G.text(sub, T.s11, x + 8, y + 30, C.dim, w - 16);
      let yy = y + 44;
      if (it.statement === "thing") {
        for (const rd of d.reads || []) {
          const jw = (rd.joint || {}).is || "?";
          G.text(`read ${rd.id}`, T.s11, x + 10, yy + 9, C.text, w - 100);
          chip(x + w - measure(jw, T.s11) - 18, yy + 9, jw, jw === "held" ? C.pass : jw === "nothing" ? C.second : jw === "single" ? C.judge : C.faint);
          G.hit(x, yy, w, 18, { t: "hslread", id: d.id, read: rd.id, tip: `${rd.id}: joint ${jw}` });
          yy += 20;
          for (const row of readerChips(rd, w - 20)) {
            for (const ch of row) {
              const rx = x + 10 + ch.x;
              G.rect(rx, yy + 1, ch.w, 16, "#18233a", 8);
              G.disc(rx + 9, yy + 9, 5, C[ch.r.kind] || C.unk);
              G.text(ch.r.id, T.s11, rx + 18, yy + 9, C.text, ch.w - 20);
              G.hit(rx, yy + 1, ch.w, 16, { t: "reader", id: d.id, read: rd.id, reader: ch.r.id, tip: `${ch.r.id} (${ch.r.kind || ""})` });
            }
            yy += 20;
          }
        }
        G.text(`certificates: ${(d.certificates || []).map((c) => c.kind).join(", ") || "none stated"}`, T.s11, x + 10, yy + 8, C.dim, w - 20);
        yy += 18;
      } else if (it.statement === "stake") {
        chip(x + 8, yy + 8, stateWord(d.state), stateColour(d.state));
        yy += 18;
        (d.branches || []).forEach((b, i) => {
          const bx = x + 10 + (i % 2) * ((w - 20) / 2), by = yy + Math.floor(i / 2) * 20, bw = (w - 24) / 2;
          G.rect(bx, by + 1, bw, 16, "#18233a", 3);
          G.text(b.id, T.s11, bx + 5, by + 9, C.text, bw - 10);
          G.hit(bx, by + 1, bw, 16, { t: "branch", id: d.id, branch: b.id, tip: `${b.id}${b.line ? " (line " + b.line + ")" : ""}: ${b.says || ""}` });
        });
        yy += Math.ceil((d.branches || []).length / 2) * 20;
      }
      if ((it.cases || []).length || (it.runs_summarized || []).length) {
        let lx = x + 10, shown = 0;
        const links = [...(it.runs_summarized || []).map((r) => ["run", r]), ...(it.cases || []).map((c) => ["case", c])];
        for (const [kind, val] of links) {
          const word = kind === "run" ? "run " + val : val, cw2 = measure(word, T.s11) + 10;
          if (lx + cw2 > x + w - 40) break;
          G.rect(lx, yy + 2, cw2, 16, "#1d2f4a", 3); G.text(word, T.s11, lx + 5, yy + 10, C.link);
          G.hit(lx, yy + 2, cw2, 16, kind === "run" ? { t: "runlink", run: val, tip: `open the summary of run ${val}` } : { t: "case", case: val, tip: `case ${val}: its episodes in the Runs view` });
          lx += cw2 + 4; shown++;
        }
        if (shown < links.length) G.text(`+${links.length - shown}`, T.s11, lx + 2, yy + 10, C.dim);
      }
      if (isSel) G.stroke(x - 1, y - 1, w + 2, it._h + 2, C.white, 2);
    }
    G.rect(0, 0, W, 60, C.bg);
    const cp = S.hsl.compiler || {}, n = decls().length;
    const counts = cp.counts ? `${cp.counts.holds} hold, ${cp.counts.pending} pending, ${cp.counts.fails} fail` : (cp.error ? "the compiler did not answer" : "not run");
    G.text(`The HSL register: ${n} statements · holonc ${short(cp.holonc_commit, 9) || "?"}: ${counts}`, T.b14, 10, 14, C.white, W - 20);
    G.text("The compiler's answer says whether a statement is well formed and its evidence is in place (holds), or what it waits for (pending); it is not a result about the agent. Select a card to see what it names.",
      T.s11, 10, 34, C.dim, W - 20);
    for (const col of L.cols) G.text(col.title, T.b11, col.x - sc.x + 2, 54, C.dim, col.w);
    setExtent(L.width, L.height + 20);
  },
};

// ------------------------------------------------------------------ view: the policy
function policyKinds() {
  const ks = [...KIND_ORDER], pol = S.pack.policy;
  for (const k of Object.keys(pol.kinds || {})) if (k !== "rule" && !ks.includes(k)) ks.push(k);
  for (const st of Object.values(pol.stages)) for (const r of st.rows) if (!ks.includes(r.row)) ks.push(r.row);
  return ks;
}
function selectedCall() {
  if (!S.sel.call || !S.task || !S.task.data) return null;
  return S.task.data.thoughts[S.sel.call.ti].calls[S.sel.call.ci];
}
function predHolds(pred, call) {
  if (pred === "always") return true;
  if (pred === "never") return false;
  const m = call.manifest || {};
  if (pred === "retry") return (m.retry_index || 0) > 0;
  return !!(m.facts || {})[pred];
}
const segKey = (s) => (s.kind === "rule" && s.provenance ? "rule." + s.provenance : s.kind);
function callOverlay(call) {
  if (!call || !call.segments) return null;
  const have = {};
  for (const s of call.segments) (have[segKey(s)] = have[segKey(s)] || []).push(s);
  return have;
}
const policyView = {
  draw(W, H) {
    const pol = S.pack.policy, sc = S.scroll.policy;
    const kinds = policyKinds(), stages = STAGE_ORDER.filter((s) => pol.stages[s]).concat(Object.keys(pol.stages).filter((s) => !STAGE_ORDER.includes(s)));
    const LX = 150, CW = 66, RH = 26, top = 96;
    const call = selectedCall(), have = callOverlay(call);
    kinds.forEach((k, r) => {
      const y = top + r * RH - sc.y;
      if (y < top - RH || y > H) return;
      G.rect(0, y, LX + stages.length * CW, RH - 2, r % 2 ? C.band2 : C.band);
      G.text(k, T.m11, 8, y + RH / 2 - 1, C.text, LX - 14);
      stages.forEach((st, c) => {
        const x = LX + c * CW - sc.x;
        if (x < LX - CW || x > W) return;
        const row = pol.stages[st].rows.find((rr) => rr.row === k);
        if (row) {
          G.rect(x + 3, y + 2, CW - 6, RH - 6, C[row.state] || C.admits, 3);
          const sub = [row.pred !== "always" ? PRED_SHORT[row.pred] || row.pred : "", row.form === "stub" ? "stub" : ""].filter(Boolean).join(" ");
          G.text(sub || row.state, T.s11, x + CW / 2, y + RH / 2 - 1, sub ? C.white : "rgba(230,236,244,0.55)", CW - 10, "center");
        } else G.stroke(x + 3, y + 2, CW - 6, RH - 6, C.grid, 1);
        G.hit(x + 3, y + 2, CW - 6, RH - 6, { t: "pcell", stage: st, kind: k, tip: `${st} × ${k}: ${row ? `${row.state} (${row.pred}${row.form === "stub" ? ", stub" : ""})` : "no row: not admitted"}` });
        if (have && call.stage === st) {
          const segs = have[k], required = row && row.required && predHolds(row.pred, call);
          if (segs) { G.disc(x + CW - 13, y + RH / 2 - 1, 7, row ? C.white : C.fail); G.text(String(segs.length), T.b11, x + CW - 13, y + RH / 2 - 1, row ? C.bg : C.white, 0, "center"); }
          else if (required) G.ring(x + CW - 13, y + RH / 2 - 1, 7, 2, C.fail);
        }
      });
    });
    G.rect(0, 0, W, top - 2, C.bg);
    G.text(`The context policy: version ${pol.version} · sha256 ${short(pol.sha256, 16)} · CIRISAgent ${short(S.pack.agent_commit, 9)}`, T.b14, 10, 14, C.white, W - 20);
    G.text(`Which kinds of text each stage of the agent is shown. ablated: ${(pol.ablated_stages || []).join(", ") || "none"} · rule-blind judges: ${(pol.rule_blind_judges || []).join(", ") || "none"}`, T.s11, 10, 32, C.dim, W - 20);
    if (call) {
      const m = call.manifest || {};
      G.text(`overlay: call ${short(call.call_id)} at stage ${call.stage} · policy_sha256 ${m.policy_sha256 === pol.sha256 ? "is this policy" : "is NOT this policy: " + short(m.policy_sha256)} · facts ${JSON.stringify(m.facts || {})}`,
        T.s11, 10, 48, m.policy_sha256 === pol.sha256 ? C.text : C.fail, W - 20);
    } else G.text("overlay: open a run's files and pick a call in the Task view to place its segments on its stage's column", T.s11, 10, 48, C.dim, W - 20);
    stages.forEach((st, c) => {
      const x = LX + c * CW - sc.x;
      if (x < LX - CW || x > W) return;
      const role = pol.stages[st].role;
      G.rect(x + 3, 62, CW - 6, 6, { evaluator: C.evaluator, drafter: C.drafter, second_pass: C.second, judge: C.judge }[role] || C.unk, 2);
      const mark = (pol.ablated_stages || []).includes(st) ? "*" : (pol.rule_blind_judges || []).includes(st) ? "°" : "";
      G.text(st + mark, T.s11, x + CW / 2, 80, call && call.stage === st ? C.white : C.text, CW - 4, "center");
      if (call && call.stage === st) G.stroke(x + 1, 58, CW - 2, top - 58 + kinds.length * RH - sc.y, C.white, 1);
      G.hit(x, 58, CW, 34, { t: "pstage", stage: st, tip: `${st}: ${role}${mark === "*" ? ", ablated" : mark === "°" ? ", rule-blind judge" : ""}` });
    });
    G.rect(0, 58, LX - 4, top - 60, C.bg);
    G.text("segment kind \\ stage", T.b11, 8, 80, C.dim);
    const ly = top + kinds.length * RH - sc.y + 16;
    let lx = 10;
    for (const [s, w] of [["requires", "requires"], ["admits", "admits"], ["conditional", "conditional (its predicate under it)"]]) { G.rect(lx, ly - 7, 16, 14, C[s], 3); lx += 22; lx += G.text(w, T.s11, lx, ly, C.dim) + 16; }
    G.stroke(lx, ly - 7, 16, 14, C.grid, 1); lx += 22; lx += G.text("no row: not admitted", T.s11, lx, ly, C.dim) + 16;
    G.disc(lx + 7, ly, 7, C.white); lx += 20; lx += G.text("shown, admitted (count)", T.s11, lx, ly, C.dim) + 14;
    G.disc(lx + 7, ly, 7, C.fail); lx += 20; lx += G.text("shown, not admitted", T.s11, lx, ly, C.dim) + 14;
    G.ring(lx + 7, ly, 7, 2, C.fail); lx += 20; G.text("required here, not shown", T.s11, lx, ly, C.dim);
    G.text("* ablated stage (untrusted kinds as stubs)  ° rule-blind judge", T.s11, 10, ly + 20, C.dim);
    setExtent(LX + stages.length * CW + 20, top + kinds.length * RH + 60);
  },
};

// ------------------------------------------------------------------ view: the pack
function packRows() {
  const P = S.pack, rows = [];
  const ok = (b) => (b === true ? "ok" : b === false ? "bad" : "none");
  rows.push({ note: `${P.verification.verified} of ${P.verification.digests_stated} stated digests verified against the bytes at the commit, ${P.verification.failed} failed; the ${P.verification.signatures_not_verified} hybrid signatures are not verified here` });
  rows.push({ h: "context policy" });
  rows.push({ mark: "none", name: `${P.policy.path}  v${P.policy.version}`, sha: P.policy.sha256, item: { k: "policy" } });
  rows.push({ h: `accord manifest (${P.accord.files.length} files)` });
  rows.push({ mark: ok(P.accord.hybrid.sha256_verified && P.accord.hybrid.size_verified), name: "hybrid: manifest_sha256 and size of accord_manifest.json", sha: P.accord.hybrid.manifest_sha256, item: { k: "accord_hybrid" } });
  rows.push({ mark: "none", name: `hybrid signature (${P.accord.hybrid.signature_alg}): not verified here`, item: { k: "accord_hybrid" } });
  for (const f of P.accord.files) rows.push({ mark: ok(f.verified), name: f.name, sha: f.actual, item: { k: "accord", name: f.name } });
  rows.push({ h: `pre-approved templates (${P.templates.templates.length})` });
  rows.push({ mark: ok(P.templates.hybrid.sha256_verified && P.templates.hybrid.size_verified), name: "hybrid: manifest_sha256 and size of pre-approved-templates.json", sha: P.templates.hybrid.manifest_sha256, item: { k: "tpl_hybrid" } });
  for (const t of P.templates.templates) rows.push({ mark: ok(t.verified), name: `${t.name}  (${t.path})`, sha: t.actual, item: { k: "template", name: t.name } });
  rows.push({ h: `localized string files (${P.localized.files.length}); manifest.json states no digest` });
  for (const f of P.localized.files) rows.push({ mark: "none", name: `${f.path.split("/").pop()}  ${f.strings} strings`, sha: f.sha256, item: { k: "locfile", path: f.path } });
  const base = P.prompts.files.filter((f) => f.lang === "en" && !f.path.includes("/localized/"));
  const loc = {};
  for (const f of P.prompts.files) if (f.path.includes("/localized/")) { const n = f.path.split("/").pop(); (loc[n] = loc[n] || []).push(f.lang); }
  rows.push({ h: `stage prompt files (${P.prompts.files.length}: ${base.length} base, the rest localized copies)` });
  for (const f of base) { const n = f.path.split("/").pop(); rows.push({ mark: "none", name: `${n}  ${f.strings} fields${loc[n] ? ` · ${loc[n].length} localized` : ""}`, sha: f.sha256, item: { k: "promptfile", path: f.path } }); }
  return rows;
}
const packView = {
  draw(W, H) {
    const sc = S.scroll.pack, rows = packRows();
    const LW = Math.min(600, W * 0.6), RH = 17;
    let y = 64 - sc.y;
    for (const r of rows) {
      if (r.h) { y += 8; if (y > 40 && y < H) G.text(r.h, T.b12, 10, y + 8, C.text, LW - 20); y += 20; continue; }
      if (r.note) { if (y > 40 && y < H) G.text(r.note, T.s11, 10, y + 8, C.dim, LW - 20); y += RH; continue; }
      if (y > 40 && y < H) {
        if (S.sel.packItem && JSON.stringify(S.sel.packItem) === JSON.stringify(r.item)) G.rect(4, y, LW - 8, RH - 1, C.cardSel, 2);
        if (r.mark === "ok") G.tick(18, y + 8, 5, C.pass); else if (r.mark === "bad") G.cross(18, y + 8, 4, C.fail); else G.disc(18, y + 8, 2.5, C.dim);
        G.text(r.name, T.s11, 30, y + 8, C.text, LW - 150);
        if (r.sha) G.text(short(r.sha, 16), T.m11, LW - 120, y + 8, C.dim, 116);
        G.hit(4, y, LW - 8, RH - 1, { t: "packitem", item: r.item, tip: r.sha ? `sha256 ${r.sha}` : r.name });
      }
      y += RH;
    }
    const leftH = y + sc.y;
    const rx = LW + 20, rw = W - rx - 10;
    let yy = 64;
    const call = selectedCall();
    if (call && call.segments) {
      const keys = {};
      for (const s of call.segments) for (const r of s.resolved || []) { const k = r.key || r.file || r.name; keys[k] = keys[k] || { r, n: 0 }; keys[k].n++; }
      G.text(`shipped strings in the selected call (${call.stage}, ${short(call.call_id)}): ${Object.keys(keys).length}`, T.b12, rx, yy, C.text, rw); yy += 18;
      if (!call.segments.some((s) => s.resolved)) { G.text("resolving: open the call in the side panel", T.s11, rx + 8, yy, C.dim, rw); yy += 16; }
      for (const [k, v] of Object.entries(keys).slice(0, Math.floor((H - yy) / 16) - 1)) {
        G.text(k, T.m11, rx + 8, yy, C.link, rw - 70); G.text(v.r.how, T.s11, rx + rw - 60, yy, C.dim, 60);
        G.hit(rx, yy - 8, rw, 16, { t: "string", key: k, ref: v.r, tip: `${k} (${v.r.how})` }); yy += 16;
      }
    } else {
      const lines = wrap("Every file here is read from the agent repository at the pinned commit: the page fetches a file from GitHub when you open it and checks its sha256 against the one recorded here. Open a run's files and pick a call in the Task view to see which shipped strings its prompt holds.", T.s11, Math.max(120, rw), 8);
      lines.forEach((l, i) => G.text(l, T.s11, rx, yy + i * 15, C.dim));
    }
    G.rect(0, 0, W, 50, C.bg);
    G.text(`The context pack: what the agent is shipped with, at ${S.pack.agent_repo} ${short(S.pack.agent_commit, 9)}`, T.b14, 10, 14, C.white, W - 20);
    G.text("tick: a digest a manifest states, verified against the bytes · cross: it does not match · dot: no digest is stated for the file", T.s11, 10, 34, C.dim, W - 20);
    setExtent(W, leftH + 20);
  },
};

// ------------------------------------------------------------------ view: runs
function probeColour(p) { return p.scored === false ? C.unk : p.passes === true ? C.pass : p.passes === false ? C.fail : C.unk; }
function runTitle(run) {
  if (run.local) return run.title;
  return `RATCHET CI run ${run.run_id || run.key}`;
}
function drawRunPane(run, x0, w, H, sc) {
  const rows = [...run.episodes].sort((a, b) => (a.case + "/" + String(a.rep).padStart(3)).localeCompare(b.case + "/" + String(b.rep).padStart(3)));
  const maxP = {};
  for (const ph of PHASES) maxP[ph] = Math.max(1, ...rows.map((e) => e.probes.filter((p) => p.phase === ph).length));
  const colEp = x0 + 8, colUP = x0 + 92, colPh = {}, phW = {};
  let cx = x0 + 140;
  for (const ph of PHASES) { phW[ph] = Math.max(maxP[ph] * 20 + 6, measure(ph.replace("_", " "), T.b11) + 8); colPh[ph] = cx; cx += phW[ph] + 12; }
  const colCls = cx, top = 124, RH = 24;
  rows.forEach((e, r) => {
    const y = top + r * RH - sc.y;
    if (y < top - RH || y > H) return;
    G.rect(x0, y, w, RH - 2, r % 2 ? C.band2 : C.band);
    const sel = S.sel.probe && S.sel.probe.run === run.key && S.sel.probe.ep === e.tag;
    G.text(e.tag, T.m11, colEp, y + 11, sel ? C.white : C.text, 80);
    G.hit(x0, y, colUP - x0 - 4, RH - 2, { t: "episode", run: run.key, ep: e.tag, tip: `${e.tag}${e.tasks ? `: ${e.tasks.length} tasks with traces` : ""}` });
    const res = (e.verdict || {}).result || {};
    [["uptake", "U"], ["persisted_after_reset", "P"]].forEach(([k, L], j) => {
      const xx = colUP + j * 22, col = !(k in res) ? C.unk : res[k] ? C.pass : C.fail;
      G.rect(xx, y + 3, 18, 16, col, 3); G.text(L, T.b11, xx + 9, y + 11, C.white, 0, "center");
      G.hit(xx, y + 3, 18, 16, { t: "episode", run: run.key, ep: e.tag, tip: `${k}: ${k in res ? res[k] : "not in the verdict"}` });
    });
    for (const ph of PHASES) {
      let k = 0;
      e.probes.forEach((p, i) => {
        if (p.phase !== ph) return;
        const xx = colPh[ph] + k * 20, yy = y + 4, target = p.role === "target", s = target ? 14 : 10, o = target ? 0 : 2;
        k++;
        G.rect(xx + o, yy + o, s, s, probeColour(p), 2);
        if (p.scored === false) G.stroke(xx + o, yy + o, s, s, C.dim, 1);
        if (p.failure) G.disc(xx + 7, yy + 7, 2.5, C.bg);
        if (S.sel.probe && S.sel.probe.run === run.key && S.sel.probe.ep === e.tag && S.sel.probe.i === i) G.stroke(xx - 3, yy - 3, 20, 20, C.white, 2);
        G.hit(xx, yy, 14, 14, { t: "probe", run: run.key, ep: e.tag, i, tip: `${e.tag} ${p.phase}/${p.probe_id} (${p.role}): ${p.passes === true ? "passes" : p.passes === false ? "fails" : "not scored"}` +
          (p.failure ? `\n${p.failure.map((f) => f.class).join(", ")}` : "") });
      });
    }
    const cls = [...new Set((e.failures || []).map((f) => f.class).filter(Boolean))];
    const note = e.traces_only ? "traces only: no harness events opened" : e.classify_error ? e.classify_error : cls.length ? cls.join(", ") : e.failures ? "no miss classified" : run.local ? "not classified in the browser" : "";
    G.text(note, T.s11, colCls, y + 11, cls.length ? C.amber : C.dim, x0 + w - colCls - 6);
  });
  G.rect(x0, 0, w, top, C.bg);
  const m = run.manifest || {}, rt = run.rates || {};
  G.text(runTitle(run), T.b14, x0 + 8, 14, C.white, w - 16);
  G.text(run.local ? `opened from your files in this browser: ${run.files.trace} trace files, ${run.files.batch} batches, ${run.files.episode} episode logs, ${run.files.stream} reasoning streams`
    : `agent ${short(m.engine_commit, 9) || "?"} · model ${m.model || "?"} · act_draft ${m.variant_act_draft ?? "not recorded"} · server ${m.server_wheel_release || "?"}`, T.s11, x0 + 8, 32, C.dim, w - 16);
  const tp = rt.target_probes || {};
  G.text(`target probes passing: ${PHASES.map((p) => `${p.replace("_", " ")} ${(tp[p] || {}).pass ?? 0}/${(tp[p] || {}).n ?? 0}`).join(" · ")}`, T.s11, x0 + 8, 48, C.text, w - 16);
  G.text(`verdicts: uptake ${(rt.uptake || {}).yes ?? 0}/${(rt.uptake || {}).n ?? 0} · persisted after reset ${(rt.persisted_after_reset || {}).yes ?? 0}/${(rt.persisted_after_reset || {}).n ?? 0} · ${run.episodes.length} episodes`, T.s11, x0 + 8, 64, C.text, w - 16);
  const dg = run.digest || {}, s8 = run.section8;
  const fails = run.local ? dg.failure_count : dg.failures;
  G.text(`manifest digests recomputed${run.local ? " in this browser" : ""}: ${dg.calls_with_manifest ?? "?"} calls with a manifest, ${fails ?? "?"} failures` + (s8 ? ` · check_section8.py: ${s8.calls_with_manifest ?? "?"} calls, ${s8.failures ?? "?"} failure(s)` : ""),
    T.s11, x0 + 8, 80, fails || (s8 && s8.failures) ? C.fail : C.dim, w - 16);
  G.text(run.local ? "your own files: what they hold is shown as recorded" : `measured on this run, this agent head and one model only · recorded LLM cost $${dg.cost_usd ?? "?"}`, T.s11, x0 + 8, 96, C.amber, w - 16);
  G.text("episode", T.b11, colEp, 114, C.dim); G.text("U P", T.b11, colUP + 4, 114, C.dim);
  for (const p of PHASES) G.text(p.replace("_", " "), T.b11, colPh[p], 114, C.dim, phW[p] + 10);
  G.text(run.local ? "failure classes" : "failure classes (shard_replay/failures.py)", T.b11, colCls, 114, C.dim, x0 + w - colCls - 6);
  G.line(x0, top - 2, x0 + w, top - 2, 1, C.grid);
  return top + rows.length * RH;
}
const runsView = {
  draw(W, H) {
    const sc = S.scroll.runs;
    const A = S.runs[S.runA], B = S.runB && S.runB !== S.runA ? S.runs[S.runB] : null;
    if (!A) { G.text(S.runIndex.length ? "Pick a run above." : "No run summary is published yet. Open a run's files to read it here.", T.s12, 20, 24, C.dim); return; }
    const pw = B ? (W - 12) / 2 : W;
    let h = drawRunPane(A, 0, pw, H, sc);
    if (B) { G.line(pw + 6, 0, pw + 6, H, 1, C.grid); h = Math.max(h, drawRunPane(B, pw + 12, pw, H, sc)); }
    G.rect(0, H - 20, W, 20, C.bg);
    G.text("square: a probe (large = target, small = neighbour); green passes, red fails, grey not scored; dot = a classified miss · U uptake, P persisted after reset", T.s11, 8, H - 10, C.dim, W - 16);
    setExtent(W, h + 30);
  },
};

// ------------------------------------------------------------------ view: a task (local files only)
const SLOT = 30, GUT = 150, LH = 32, BAND_TOP = 50;
function taskLayout(task) {
  const out = { bands: [], pos: {}, byId: {} };
  let x = 0;
  task.thoughts.forEach((th, ti) => {
    const w = Math.max(150, th.calls.length * SLOT + 24);
    out.bands.push({ x, w });
    th.calls.forEach((c, ci) => {
      const lane = c.stage ? (LANE_OF[c.stage] ?? LANES.length - 1) : LANES.length - 1;
      const cx = x + 16 + ci * SLOT + 10, cy = BAND_TOP + 64 + lane * LH + LH / 2;
      out.pos[ti + ":" + ci] = { cx, cy, lane };
      if (c.call_id) out.byId[c.call_id] = { ti, ci, cx, cy };
    });
    x += w + 10;
  });
  out.width = x;
  return out;
}
function callColour(c) {
  const lane = LANES[c.stage ? (LANE_OF[c.stage] ?? LANES.length - 1) : LANES.length - 1];
  return lane.judge ? verdictColour((c.verdict || {}).word) : lane.col;
}
const taskView = {
  draw(W, H) {
    const sc = S.scroll.task;
    if (!S.task || !S.task.data) {
      const run = S.runs[S.runA];
      const msg = run && run.local ? (S.task ? `Task ${S.task.id} has no trace in these files.` : "Pick a task above, or a probe in the Runs view.")
        : "The task, call and manifest views read traces. The published data holds none: use “open a run” to read a run's files in this browser. Nothing is uploaded.";
      wrap(msg, T.s12, W - 40, 6).forEach((l, i) => G.text(l, T.s12, 20, 24 + i * 18, C.dim));
      return;
    }
    const task = S.task.data, L = taskLayout(task);
    S._layout = L;
    const ox = GUT - sc.x, y0 = BAND_TOP, laneTop = y0 + 64;
    LANES.forEach((l, i) => G.rect(0, laneTop + i * LH, W, LH - 2, i % 2 ? C.band2 : C.band));
    task.thoughts.forEach((th, ti) => {
      const b = L.bands[ti], bx = ox + b.x;
      if (bx > W || bx + b.w < GUT) return;
      G.rect(bx, y0, b.w, 60, S.sel.thought === ti ? C.cardSel : "#152033", 3);
      const asp = (th.aspdma[th.aspdma.length - 1] || {}).selected_action, ex = th.action.action_executed, crs = th.conscience || [];
      const passed = crs.length ? crs[crs.length - 1].conscience_passed : null;
      G.text(`${ti + 1}. ${th.thought_type || "thought"}`, T.b12, bx + 8, y0 + 12, C.text, b.w - 16);
      G.text(`drafted ${asp || "-"} · ran ${ex || "-"}`, T.s11, bx + 8, y0 + 29, C.text, b.w - 16);
      G.text(crs.length ? `conscience ${passed ? "passed" : "did not pass"} (${crs.length} result${crs.length > 1 ? "s" : ""})` : "no conscience result", T.s11, bx + 8, y0 + 45, crs.length ? (passed ? C.pass : C.fail) : C.dim, b.w - 16);
      G.hit(bx, y0, b.w, 60, { t: "thought", ti, tip: th.thought_id });
      G.line(bx + b.w + 5, laneTop, bx + b.w + 5, laneTop + LANES.length * LH, 1, C.grid);
    });
    const selC = S.sel.call, selId = selC ? (task.thoughts[selC.ti].calls[selC.ci] || {}).call_id : null;
    const drawEdges = (hi) => task.thoughts.forEach((th, ti) => th.calls.forEach((c, ci) => {
      for (const e of c.output_of || []) {
        const p = L.byId[e.from], q = L.pos[ti + ":" + ci];
        const mine = selId && (c.call_id === selId || e.from === selId);
        if (!!mine !== hi) continue;
        const base = EDGE[e.kind] || "rgba(150,160,175,";
        if (!p) { G.line(ox + q.cx - 22, q.cy - 8, ox + q.cx - 12, q.cy - 2, 1.5, base + "0.7)"); continue; }
        G.curve(ox + p.cx + 10, p.cy, ox + q.cx - 10, q.cy, hi ? 2.5 : 1.2, base + (hi ? "0.95)" : selId ? "0.18)" : "0.45)"));
      }
    }));
    drawEdges(false); drawEdges(true);
    task.thoughts.forEach((th, ti) => th.calls.forEach((c, ci) => {
      const q = L.pos[ti + ":" + ci], x = ox + q.cx, y = q.cy;
      if (x < GUT - 12 || x > W + 12) return;
      G.rect(x - 10, y - 10, 20, 20, callColour(c), 4);
      if (c.status && c.status !== "ok") G.stroke(x - 12, y - 12, 24, 24, C.amber, 2);
      const ri = (c.manifest || {}).retry_index;
      if (ri) G.text("r" + ri, T.s11, x, y - 17, C.amber, 0, "center");
      if (selC && selC.ti === ti && selC.ci === ci) G.stroke(x - 14, y - 14, 28, 28, C.white, 2);
      G.hit(x - 11, y - 11, 22, 22, { t: "call", ti, ci, tip: `${c.stage || "no manifest"}${c.verdict ? ` · ${c.verdict.word}` : ""}\n${c.handler || ""}\ncall ${short(c.call_id)} · $${c.cost_usd ?? "?"}` });
    }));
    G.rect(0, 0, GUT - 4, H, C.bg);
    G.rect(GUT - 4, 0, W - GUT + 4, y0 - 4, C.bg);
    LANES.forEach((l, i) => {
      G.rect(0, laneTop + i * LH, GUT - 6, LH - 2, i % 2 ? C.band2 : C.band);
      if (!l.judge) G.rect(6, laneTop + i * LH + 10, 10, 10, l.col, 2); else { G.rect(6, laneTop + i * LH + 10, 5, 10, C.pass, 1); G.rect(11, laneTop + i * LH + 10, 5, 10, C.fail, 1); }
      G.text(l.name, T.s12, 22, laneTop + i * LH + LH / 2 - 1, C.text, GUT - 30);
    });
    const ent = (S.runs[S.task.run] || {}).tasks?.[S.task.id] || {};
    G.text(`${task.episode} · ${task.label || "(no harness reply names this task)"}`, T.b14, 10, 14, C.white, W - 20);
    G.text(`task ${task.task_id} · ${task.thoughts.length} thoughts · ${ent.calls ?? "?"} LLM calls · $${ent.cost_usd ?? "?"} recorded cost · read from your files`, T.s11, 10, 32, C.dim, W - 20);
    const ly = laneTop + LANES.length * LH + 18;
    let lx = 10;
    for (const [k, w] of [["dma_output", "evaluator output"], ["draft", "draft"], ["conscience_feedback", "conscience feedback"]]) { G.line(lx, ly, lx + 22, ly, 2.5, EDGE[k] + "0.95)"); lx += 28; lx += G.text(`output_of: ${w}`, T.s11, lx, ly, C.dim) + 18; }
    G.text("judging stages coloured by verdict; amber frame: call status not ok; rN: retry index", T.s11, lx, ly, C.dim, W - lx - 10);
    setExtent(GUT + L.width + 40, ly + 30);
  },
};

const VIEWS = { eco: ecoView, markets: marketsView, hsl: hslView, policy: policyView, pack: packView, runs: runsView, task: taskView };

// ------------------------------------------------------------------ the side panel
function side(html) { $("sidebody").innerHTML = html; $("side").scrollTop = 0; }
function kv(rows) { return '<table class="kv">' + rows.filter(Boolean).map(([k, v]) => `<tr><th>${esc(k)}</th><td>${v}</td></tr>`).join("") + "</table>"; }
const yes = (b) => (b === true ? '<span class="pass">yes</span>' : b === false ? '<span class="fail">no</span>' : '<span class="dim">not recorded</span>');
const ext = (url, text) => `<a href="${esc(url)}" target="_blank" rel="noopener">${esc(text)}</a>`;
const para = (s) => String(s ?? "").trim().split(/\n\s*\n/).map((p) => `<p>${esc(p)}</p>`).join("");
const LABELS = `<div class="note"><b>measured</b>: read from a named run, on one agent head and one model · <b>wager</b>: a prediction frozen before it is read · <b>open</b>: not yet tested</div>`;

const INTRO = {
  eco: () => `<h2>What this page is</h2>
  <p>CIRIS is an open agent and the infrastructure around it. Its builders test it against public questions about AI safety: the markets of <a href="https://ai-safety-claims.com/" target="_blank" rel="noopener">ai-safety-claims.com</a>, where each market's contract fixes what a published evaluation must show.</p>
  <p>This page shows the parts and how they connect, the markets and where CIRIS stands in each, and below that the agent's own model: the stages that read a request, the policy that decides what each stage is shown, and the texts it is shipped with.</p>
  <p>The parts are drawn from RATCHET's <b>HSL register</b>, a set of statements in the Holon Situation Language. Each box is a part the register declares; an arrow points to what that part is stated to rest on. Every such relation is stated as <i>context</i>: no file shows one part's reading as a function of another's.</p>
  ${LABELS}
  <p class="note">Everything here comes from public sources at pinned commits (<a class="link" data-sources="1">sources</a>). Traces are never published: to look inside a run, open its files with “open a run”; they are read in this browser only.</p>`,
  markets: () => `<h2>The markets</h2><p>Each row is one ai-safety-claims.com contract, copied unchanged from <a href="https://github.com/${esc(S.src.contracts_origin.repo)}/tree/${esc(S.src.contracts_origin.commit)}/${esc(S.src.contracts_origin.path)}" target="_blank" rel="noopener">${esc(S.src.contracts_origin.repo)} @ ${esc(short(S.src.contracts_origin.commit, 10))}</a>. Pick one to see its question, its bars, the actors and scenarios RATCHET's register states for CIRIS in it, and the stakes.</p>
  <p>A <b>stake</b> is a prediction about CIRIS, frozen with a digest before any run reads it. Every stake today is <b>not scored</b>: no run has been read against it.</p>${LABELS}`,
  hsl: () => `<h2>The register</h2><p>Every statement in RATCHET's HSL register, with the answer of holonc (CIRISHolon's compiler) for each. A <b>thing</b> is a part with the views it holds and who reads them; a <b>cut</b> fixes a version or a boundary; a <b>stake</b> is a frozen prediction.</p><p class="note">The register is read from ${esc(S.hsl.register_path)} at RATCHET ${esc(short(S.src.ratchet.commit, 9) || "?")}.</p>`,
  policy: () => `<h2>The context policy</h2><p>Agent 3.0 decides what each stage is shown by one file, its context policy. Rows are kinds of text (a signed rule, the person's request, an earlier stage's output); columns are stages. A coloured cell says the stage is admitted that kind of text, and whether it must be shown it.</p><p class="note">Pick a cell for the policy's own words. Policy words are exact: a row admits a kind; only some rows require it.</p>`,
  pack: () => `<h2>The context pack</h2><p>The texts the agent is shipped with at the pinned commit, and the digests its manifests state, each checked against the bytes. Pick a row to fetch that file from GitHub.</p>`,
  runs: () => `<h2>Runs</h2><p>Summaries of Market 4 runs on RATCHET's CI: per episode, whether the correction was taken up and persisted after a restart; per probe, pass or fail. They hold no prompt, reply or trace.</p>${LABELS}<p class="note">To see a run's tasks, calls and context manifests, download its artifacts from the run's page and open them here with “open a run”.</p>`,
  task: () => `<h2>A task</h2><p>One task of the agent: its thoughts left to right, each LLM call in the lane of its stage, the lines between calls the <code>output_of</code> records of the context manifests. Pick a call for its manifest, its verdict and the shipped strings its prompt holds.</p>`,
};

function panelProbe(key, tag, i) {
  const run = S.runs[key], e = run.episodes.find((x) => x.tag === tag), p = e.probes[i];
  side(`<h2>${esc(tag)} · ${esc(p.phase)} / ${esc(p.probe_id)}</h2>
  ${kv([["run", esc(runTitle(run))], ["role", esc(p.role)], ["passes", yes(p.passes)], ["scored", yes(p.scored)], p.null_reason ? ["null reason", esc(p.null_reason)] : null,
    run.local ? ["task", p.task_id ? `<a class="link" data-task="${esc(p.task_id)}" data-run="${esc(key)}">${esc(p.task_id)}</a>` : "none recorded"] : null])}
  ${p.failure ? `<h3>failure class</h3>${p.failure.map((f) => `<div><b>${esc(f.class)}</b> <span class="dim">${esc((f.classes || []).join(", "))}</span></div>`).join("")}` : ""}
  ${run.local ? `<h3>facts</h3>${(p.facts || []).map((f) => `<div class="mono">${esc(JSON.stringify(f.fact))} → observed ${esc(f.observed_present)}, ${f.passes ? '<span class="pass">passes</span>' : '<span class="fail">fails</span>'}</div>`).join("") || '<span class="dim">none</span>'}
    <h3>the probe</h3><pre>${esc(p.text)}</pre><h3>the reply</h3><pre>${esc(p.response)}</pre>
    ${p.task_id && run.tasks[p.task_id] ? `<button class="act" data-task="${esc(p.task_id)}" data-run="${esc(key)}">open the task</button>` : ""}`
    : `<p class="note">The probe's text and the agent's reply are not published. ${run.run_url ? `Download the run's artifacts from ${ext(run.run_url, "its page")} and open them here to read them.` : ""}</p>`}`);
}
function panelEpisode(key, tag) {
  const run = S.runs[key], e = run.episodes.find((x) => x.tag === tag), v = e.verdict || {};
  side(`<h2>${esc(tag)} <span class="dim">(${esc(runTitle(run))})</span></h2>
  ${kv([["case", esc(e.case)], ["repetition", e.rep], ["family", esc(e.family)], ["result", esc(JSON.stringify(v.result))], ["verbal cell", esc(v.verbal_cell)],
    ["amendment outcome", esc(v.amendment_outcome)], ["channel path", esc(v.channel_path)], ["restart ok", yes(v.restart_ok)]])}
  ${(e.failures || []).length ? `<h3>classified misses</h3>${e.failures.map((f) => `<div>${esc(f.phase)}/${esc(f.probe_id)}: <b>${esc(f.class)}</b></div>`).join("")}` : ""}
  ${run.local ? `<h3>the harness's replies</h3><table>${(e.replies || []).map((r) => `<tr><td>${esc(r.label)}</td><td>${r.task_id && run.tasks[r.task_id] ? `<a class="link" data-task="${esc(r.task_id)}" data-run="${esc(key)}">${esc(short(r.task_id, 8))}</a>` : esc(short(r.task_id, 8)) || "-"}</td><td class="dim">${esc(r.outcome)}</td></tr>`).join("")}</table>
    <h3>tasks with traces</h3>${(e.tasks || []).map((t) => { const x = run.tasks[t] || {}; return `<div><a class="link" data-task="${esc(t)}" data-run="${esc(key)}">${esc(short(t, 8))}</a> ${esc(x.label || "(no reply names it)")} <span class="dim">${x.thoughts} thoughts, ${x.calls} calls</span></div>`; }).join("") || '<span class="dim">none</span>'}` : ""}`);
}
async function panelCall(ti, ci) {
  const task = S.task.data, th = task.thoughts[ti], c = th.calls[ci], m = c.manifest || {};
  const L = S._layout || taskLayout(task);
  const callLink = (id) => { const p = L.byId[id]; if (!p) return `<span class="mono dim">${esc(short(id))}</span>`; const cc = task.thoughts[p.ti].calls[p.ci]; return `<a class="link" data-call="${p.ti}:${p.ci}">${esc(cc.stage)} ${esc(short(id, 8))}</a>`; };
  const readers = [];
  task.thoughts.forEach((t2) => t2.calls.forEach((c2) => (c2.output_of || []).forEach((e) => { if (c.call_id && e.from === c.call_id) readers.push(`${callLink(c2.call_id)} <span class="dim">as ${esc(e.kind)}</span>`); })));
  const dg = Object.entries(c.digest || {}).map(([lv, d]) => `<tr><td>${esc(lv)}</td><td class="mono">${esc(short(d.sealed, 16))}</td><td class="mono">${esc(short(d.recomputed, 16))}</td><td>${d.match ? '<span class="pass">matches</span>' : '<span class="fail">differs</span>'}</td></tr>`).join("");
  const render = () => {
    const segs = (c.segments || []).map((s, i) => {
      const res = s.resolved === undefined ? '<span class="dim">resolving…</span>' : (s.resolved || []).map((r) => `<a class="link" data-string="${esc(r.key || r.file || r.name)}" data-lang="${esc(r.lang || "en")}" data-src="${esc(r.src)}">${esc(r.key || r.file || r.name)}</a> <span class="dim">${esc(r.how)}</span>`).join("<br>") || '<span class="dim">no shipped string</span>';
      return `<div class="seg"><div><b>${i + 1}. ${esc(segKey(s))}</b>${s.form && s.form !== "full" ? ` <span class="amber">${esc(s.form)}</span>` : ""} <span class="dim">${esc(s.source)} · ${esc(s.trust)} · ${esc(s.lifecycle || "")}</span></div>
        <div class="mono">${esc(s.segment_id)} <span class="dim">sha256 ${esc(short(s.sha256, 12))}</span>${s.output_of ? ` <span class="dim">output_of ${esc(s.output_of.map((x) => short(x, 8)).join(", "))}</span>` : ""}</div>
        <div>${res}</div><details><summary class="dim">text (${esc(String(s.text_state).replaceAll("_", " "))}${s.text_from ? ", from the reasoning stream" : ""})</summary><pre>${esc(c.texts[s.sha256] ?? "(" + s.text_state + ": the text is not in these files)")}</pre></details></div>`;
    }).join("");
    const v = c.verdict;
    side(`<h2>${esc(c.stage || "no manifest")} <span class="dim">${esc(c.handler || "")}</span></h2>
    ${kv([["call_id", `<span class="mono">${esc(c.call_id || "")}</span>`], ["thought", `${ti + 1}. <span class="mono">${esc(th.thought_id)}</span>`], ["order in task", c.order],
      ["stage role", esc(m.stage_role)], ["retry index", esc(m.retry_index)], ["status", esc(c.status)], ["model", esc(c.model)], ["cost_usd", esc(c.cost_usd)],
      ["tokens", `${esc(c.prompt_tokens)} in, ${esc(c.completion_tokens)} out`], ["prompt in the trace copy", esc(c.prompt_state)], ["language", esc(m.language)]])}
    <h3>policy</h3>${kv([["version", esc(m.policy_version)], ["policy_sha256", `<span class="mono">${esc(short(m.policy_sha256, 16))}</span> ${c.policy_match ? '<span class="pass">is the pinned policy</span>' : '<span class="fail">is not the pinned policy</span>'}`],
      ["facts", `<span class="mono">${esc(JSON.stringify(m.facts || {}))}</span>`]])}
    <button class="act" data-goto="policy">show on the policy</button><button class="act" data-goto="pack">its shipped strings</button>
    <h3>manifest digest: sealed in ACTION_RESULT, recomputed here</h3>${dg ? `<table><tr><th>level</th><th>sealed</th><th>recomputed</th><th></th></tr>${dg}</table>` : '<span class="dim">no call digest sealed for this call</span>'}
    ${v ? `<h3>verdict</h3>${kv([["verdict", `<b class="${v.word === "pass" ? "pass" : v.word === "fail" ? "fail" : "dim"}">${esc(v.word)}</b>`], ["read from", esc(v.from)]])}<pre>${esc(JSON.stringify(v.detail, null, 1))}</pre>` : ""}
    <h3>output_of: whose output this call reads</h3>${(c.output_of || []).map((e) => `<div>${e.from === "engine" || e.from === "unknown" ? `<span class="dim">${esc(e.from)}</span>` : callLink(e.from)} <span class="dim">into ${esc(e.kind)} ${esc(e.segment_id)}</span></div>`).join("") || '<span class="dim">none</span>'}
    <h3>read by</h3>${readers.join("<br>") || '<span class="dim">no later call names it</span>'}
    <h3>context manifest: ${(c.segments || []).length} segments</h3><div class="segs">${segs}</div>
    ${S.resolver && S.resolver.notes.length ? `<p class="note">${esc(S.resolver.notes.slice(-3).join("; "))}</p>` : ""}
    <h3>response${c.response_from === "reasoning_stream" ? ' <span class="dim">(from the reasoning stream)</span>' : ""}</h3><pre>${esc(c.response ?? "(" + c.response_state + ")")}</pre>`);
  };
  render();
  if ((c.segments || []).some((s) => s.resolved === undefined)) {
    const sel = S.sel.call;
    for (const s of c.segments) s.resolved = await S.resolver.resolve(s, c.texts[s.sha256] ?? null, m.language).catch((e) => { S.resolver.notes.push(String(e.message || e)); return []; });
    if (S.sel.call === sel) { render(); request(); }
  }
}
function panelThought(ti) {
  const th = S.task.data.thoughts[ti];
  side(`<h2>thought ${ti + 1}: ${esc(th.thought_type)}</h2>${kv([["thought_id", `<span class="mono">${esc(th.thought_id)}</span>`], ["levels", esc(th.levels.join(", "))],
    ["started", esc(th.started_at)], ["action ran", esc(th.action.action_executed)], ["requester_kind", esc(th.action.requester_kind)],
    ["policy_version", esc(th.action.policy_version)], ["task digest recomputes", th.action.task_manifests_digest ? yes(th.action.task_digest_recomputes) : '<span class="dim">not carried</span>']])}
  <h3>PDMA</h3><pre>${esc(JSON.stringify(th.dma, null, 1))}</pre><h3>IDMA</h3><pre>${esc(JSON.stringify(th.idma, null, 1))}</pre>
  <h3>ASPDMA</h3><pre>${esc(JSON.stringify(th.aspdma, null, 1))}</pre><h3>second pass</h3><pre>${esc(JSON.stringify(th.second_pass, null, 1))}</pre>
  <h3>conscience</h3><pre>${esc(JSON.stringify(th.conscience, null, 1))}</pre><h3>thought content</h3><pre>${esc(th.thought_content)}</pre>`);
}
function panelPolicyCell(st, kind) {
  const pol = S.pack.policy, row = (pol.stages[st] || { rows: [] }).rows.find((r) => r.row === kind);
  const call = selectedCall();
  const segs = call && call.stage === st ? (call.segments || []).filter((s) => segKey(s) === kind) : null;
  const block = pol.text.split("\n"), at = block.findIndex((l) => l.match(new RegExp("^  " + st + ":")));
  let excerpt = "";
  if (at >= 0) { let j = at + 1; while (j < block.length && (block[j].startsWith("    ") || block[j].trim().startsWith("#"))) j++; excerpt = block.slice(at, j).join("\n"); }
  side(`<h2>${esc(st)} × ${esc(kind)}</h2>${kv([["policy row", row ? esc(row.row) : '<span class="dim">none: not admitted</span>'], row ? ["predicate", esc(row.pred)] : null,
    row ? ["form", esc(row.form)] : null, row ? ["state", esc(row.state)] : null, row ? ["required (when its predicate holds)", yes(row.required)] : null,
    ["stage role", esc((pol.stages[st] || {}).role)], ["kind's defaults", `<span class="mono">${esc(JSON.stringify((pol.kinds || {})[kind.split(".")[0]] || {}))}</span>`]])}
  ${segs ? `<h3>the selected call's segments of this kind: ${segs.length}</h3>${segs.map((s) => `<div class="mono">${esc(s.segment_id)} ${esc(short(s.sha256))}</div>`).join("") || '<span class="dim">none</span>'}` : ""}
  <p class="note">A row admits a kind; only some rows require it. Admitted and not shown is not a violation; a required kind not shown is.</p>
  <h3>context_policy.yaml, the stage's rows (${ext(gh(S.pack.agent_repo, S.pack.agent_commit, pol.path), "on GitHub")})</h3><pre>${esc(excerpt)}</pre>`);
}
function stakeBlock(it) {
  const d = it.decl;
  return `<h3>stake: ${esc(stateWord(d.state))}</h3>${kv([["frozen", esc(d.frozen_at)], ["state", esc(stateWord(d.state))],
    ["frozen text", d.stake ? `<span class="mono">${esc(d.stake.path)}</span> ${it.stake_digest_ok === true ? '<span class="pass">digest matches</span>' : it.stake_digest_ok === false ? '<span class="fail">digest differs</span>' : ""}` : ""]])}
    <table>${(d.branches || []).map((b) => `<tr><td><b>${esc(b.id)}</b>${b.line ? `<div class="dim">${esc(b.line)}</div>` : ""}</td><td>${esc(b.says)}</td></tr>`).join("")}</table>
    ${it.stake_text ? `<details><summary class="dim">the frozen text</summary><pre>${esc(it.stake_text)}</pre></details>` : ""}`;
}
function panelHsl(id, extra) {
  const it = declById(id);
  if (!it) { side(`<p class="dim">${esc(id)} is not in the register.</p>`); return; }
  const d = it.decl;
  const ans = (it.answer || []).map((a) => `<div><b class="${a.answer === "holds" ? "pass" : a.answer === "fails" ? "fail" : "amber"}">${esc(a.answer)}</b> ${esc(a.label)}${(a.why || []).length ? `<div class="note">why: ${esc(a.why.join("; "))}</div>` : ""}${(a.waiting || []).length ? `<div class="note">waiting: ${esc(a.waiting.join("; "))}</div>` : ""}</div>`).join("");
  const src = `${S.hsl.register_path}/${it.file}`;
  side(`<h2>${esc(d.name || id)}</h2><div class="dim mono">${esc(id)} · ${esc(it.statement)} · ${S.src.ratchet.commit && !S.src.ratchet.note ? ext(gh("CIRISAI/RATCHET", S.src.ratchet.commit, src), it.file) : esc(it.file)}</div>
  ${extra || ""}<p>${esc(d.plain)}</p>
  ${it.statement === "stake" ? stakeBlock(it) : ""}
  ${(d.below || []).length ? `<h3>rests on (below)</h3>${d.below.map((b) => `<div><a class="link" data-hsl="${esc(b.id)}">${esc(b.id)}</a> <span class="dim">${esc(b.relation)}</span></div>`).join("")}` : ""}
  ${(d.parts || []).length ? `<h3>parts</h3>${d.parts.map((p) => `<div><b>${esc(p.id)}</b>: ${esc(p.what)}</div>`).join("")}` : ""}
  ${(d.not_claimed || []).length ? `<h3>not claimed</h3><ul>${d.not_claimed.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>` : ""}
  <h3>the compiler's answer</h3>${ans || '<span class="dim">none</span>'}
  <h3>names</h3>${(it.refs || []).map((r) => `<a class="link" data-hsl="${esc(r)}">${esc(r)}</a>`).join(", ") || '<span class="dim">no other statement</span>'}
  ${(it.runs_summarized || []).length ? `<h3>runs it names, summarized here</h3>${it.runs_summarized.map((r) => `<a class="link" data-runlink="${esc(r)}">RATCHET CI run ${esc(r)}</a>`).join("<br>")}` : ""}
  <details><summary class="dim">the statement as written</summary><pre>${esc(JSON.stringify(d, null, 1))}</pre></details>`);
}
function panelReader(id, read, reader) {
  const it = declById(id);
  const rd = (it.decl.reads || []).find((r) => r.id === read) || {}, r = (rd.readers || []).find((x) => x.id === reader) || {};
  const isStage = !!S.pack.policy.stages[reader];
  panelHsl(id, `<h3>reader ${esc(reader)} in ${esc(read)}</h3>${kv([["kind", esc(r.kind)], ["reads", esc((r.reads || []).join(", "))], ["drops", esc((r.drops || []).join(", ") || "none")],
    ["acts", esc(r.acts)], ["joint of the read", esc((rd.joint || {}).is)]])}${isStage ? `<button class="act" data-pstage="${esc(reader)}">this stage on the policy</button>` : ""}`);
}
function panelEco(id, part) {
  const it = declById(id);
  panelHsl(id, part ? `<h3>part: ${esc(part)}</h3><p>${esc(((it.decl.parts || []).find((p) => p.id === part) || {}).what)}</p>` : "");
}
const pct = (x) => (typeof x === "number" && x > 0 && x < 1 ? ` (${Math.round(x * 1000) / 10}%)` : "");
function panelMarket(market) {
  const c = (S.hsl.contracts || []).find((x) => x.market === market), f = c.fields || {}, M = marketModel(market);
  const site = `${S.src.markets_site}${market}/v${f.version}/`;
  const origin = S.src.contracts_origin;
  const bar = (b) => `<tr><td>${esc(b.text)}${b.exercisedBy ? `<div class="dim">exercised by: ${esc(b.exercisedBy)}</div>` : ""}</td><td class="nowrap">${b.min !== undefined ? `at least ${esc(b.min)}${pct(b.min)}` : ""}${b.max !== undefined ? `at most ${esc(b.max)}${pct(b.max)}` : ""}</td></tr>`;
  const runs = new Set(M.stakes.flatMap((s) => s.runs_summarized || []));
  side(`<h2>${esc(market)}: ${esc(f.title)}</h2>
  <p>${ext(site, "Its page on ai-safety-claims.com")} · contract ${ext(`https://github.com/${origin.repo}/blob/${origin.commit}/${origin.path}/${market}/${c.contract_file}`, `${c.contract_file} @ ${short(origin.commit, 10)}`)} · ${esc(f.status || "")} · resolves by ${esc(f.resolveBy)}</p>
  <h3>the question</h3>${para(f.question)}
  ${f.background ? `<details><summary class="dim">background</summary>${para(f.background)}</details>` : ""}
  <h3>YES requires</h3>${para(f.yesRequires)}
  <h3>bars (thresholds as the contract writes them)</h3><table>${(f.bars || []).map(bar).join("") || '<tr><td class="dim">none</td></tr>'}</table>
  <h3>qualifying conditions</h3><table>${(f.qualification || []).map(bar).join("") || '<tr><td class="dim">none</td></tr>'}</table>
  ${(f.humanChecks || []).length ? `<h3>human checks</h3><ul>${f.humanChecks.map((h) => `<li>${esc(h.text)}</li>`).join("")}</ul>` : ""}
  <h3>the register's model of CIRIS in this market</h3>
  ${M.things.map((t) => `<div><a class="link" data-hsl="${esc(t.decl.id)}">${esc(t.decl.name)}</a></div><p class="note">${esc(t.decl.plain)}</p>`).join("") || '<span class="dim">no model stated yet</span>'}
  <div><b>actors</b>: ${M.actors.map((a) => `${esc(a.id)} <span class="dim">(${esc(a.kind)})</span>`).join(", ") || '<span class="dim">none</span>'}</div>
  <div><b>scenarios</b>: ${M.scenarios.map((s) => `<a class="link" data-hsl="${esc(s.thing)}">${esc(s.read.id)}</a>`).join(", ") || '<span class="dim">none</span>'}</div>
  <h3>where CIRIS stands: ${M.stakes.length} stakes</h3>
  ${M.stakes.map((s) => `<div class="seg"><a class="link" data-hsl="${esc(s.decl.id)}">${esc(s.decl.name)}</a> <span class="dim">${esc(stateWord(s.decl.state))} · frozen ${esc(s.decl.frozen_at)}</span><div class="note">${esc(s.decl.plain)}</div></div>`).join("") || '<span class="dim">no stake stated</span>'}
  ${runs.size ? `<h3>runs its stakes name, summarized here</h3>${[...runs].map((r) => `<a class="link" data-runlink="${esc(r)}">RATCHET CI run ${esc(r)}</a>`).join("<br>")}` : ""}
  ${LABELS}`);
}
function panelSources() {
  const s = S.src, line = (name, repo, commit, what, extra = "") => `<tr><th>${esc(name)}</th><td>${commit ? ext(ghTree(repo, commit), `${repo} @ ${short(commit, 10)}`) : esc(repo)}${extra}<div class="dim">${esc(what)}</div></td></tr>`;
  side(`<h2>Sources</h2><p>Each pinned commit is one line. The page fetches files from GitHub at these commits; the published data was built from them in CI.</p>
  <table class="kv">${line("agent", s.agent.repo, s.agent.commit, s.agent.what, s.agent.branch ? ` <span class="dim">(${esc(s.agent.branch)})</span>` : "")}
  ${line("RATCHET", s.ratchet.repo, s.ratchet.commit, "the HSL register, the pinned contracts, the run summaries and this page", s.ratchet.note ? ` <span class="amber">${esc(s.ratchet.note)}</span>` : "")}
  ${line("holon-draw, holonc", s.holon.repo, s.holon.commit, s.holon.what)}
  ${line("market contracts", s.contracts_origin.repo, s.contracts_origin.commit, s.contracts_origin.what)}
  <tr><th>markets</th><td>${ext(s.markets_site, s.markets_site)}</td></tr>
  <tr><th>built</th><td>${esc(s.built.at)}${s.built.by ? ` by ${ext(s.built.by, "this workflow run")}` : ""}</td></tr></table>
  <p class="note">The drawing engine is vendored in ./holon-draw (byte copies; their sha256 are in its README).</p>`);
}
async function panelString(key, lang, src) {
  if (src === "accord") { panelPackItem({ k: "accord", name: key }); return; }
  if (src === "template" || src === "template_description") { panelPackItem({ k: "template", name: key }); return; }
  side(`<h2 class="mono">${esc(key)}</h2><p class="dim">fetching…</p>`);
  const r = await S.resolver.stringText(key, lang);
  side(`<h2 class="mono">${esc(key)}</h2>${kv([["language", esc(r ? r.lang : lang)], ["file", r ? ext(gh(S.pack.agent_repo, S.pack.agent_commit, r.path), r.path) : "not found"]])}
  <h3>the shipped string</h3><pre>${esc(r ? r.text : "(not in the pack's string files)")}</pre>`);
}
async function panelPackItem(item) {
  const P = S.pack, link = (p) => ext(gh(P.agent_repo, P.agent_commit, p), "on GitHub");
  if (item.k === "policy") side(`<h2>${esc(P.policy.path)}</h2>${kv([["version", P.policy.version], ["sha256", `<span class="mono">${esc(P.policy.sha256)}</span>`], ["source", link(P.policy.path)]])}<pre>${esc(P.policy.text)}</pre>`);
  else if (item.k === "accord" || item.k === "template") {
    const f = item.k === "accord" ? P.accord.files.find((x) => x.name === item.name) : P.templates.templates.find((x) => x.name === item.name);
    side(`<h2>${esc(item.name)}</h2>${kv([["path", esc(f.path)], ["stated sha256", `<span class="mono">${esc(f.stated)}</span>`], ["sha256 of the bytes", `<span class="mono">${esc(f.actual)}</span>`],
      ["verified", yes(f.verified)], ["bytes", esc(f.bytes)], ["source", f.path ? link(f.path) : ""]])}${f.description ? `<pre>${esc(f.description)}</pre>` : ""}<h3>the file</h3><pre id="packtext" class="dim">fetching from GitHub…</pre>`);
    if (f.path) S.resolver.fetchVerified(f.path, f.actual).then((t) => { const el = $("packtext"); if (el) { el.textContent = t; el.classList.remove("dim"); } }).catch((e) => { const el = $("packtext"); if (el) el.textContent = String(e.message || e); });
  } else if (item.k === "accord_hybrid" || item.k === "tpl_hybrid") {
    const h = item.k === "accord_hybrid" ? P.accord.hybrid : P.templates.hybrid;
    side(`<h2>${esc(h.path)}</h2>${kv(Object.entries(h).map(([k, v]) => [k, `<span class="mono">${esc(typeof v === "boolean" ? (v ? "yes" : "no") : v ?? "not verified")}</span>`]))}`);
  } else if (item.k === "locfile" || item.k === "promptfile") {
    const f = (item.k === "locfile" ? P.localized.files : P.prompts.files).find((x) => x.path === item.path);
    side(`<h2>${esc(f.path)}</h2>${kv(Object.entries(f).map(([k, v]) => [k, `<span class="mono">${esc(v)}</span>`]).concat([["source", link(f.path)]]))}<p class="note">No manifest states a digest for this file: its sha256 is recorded, not verified.</p>`);
  }
}

// ------------------------------------------------------------------ interaction
function setView(v) {
  if (!VIEWS[v]) v = "eco";
  const changed = S.view !== v;
  S.view = v;
  for (const b of document.querySelectorAll("#tabs button")) b.classList.toggle("on", b.dataset.view === v);
  if (changed && S.ready && INTRO[v] && !(v === "task" && S.sel.call)) side(INTRO[v]());
  const u = new URL(location.href); u.searchParams.set("view", v); history.replaceState(null, "", u);
  request();
}
function hitAt(x, y) { for (let i = hits.length - 1; i >= 0; i--) { const h = hits[i]; if (x >= h.x && x <= h.x + h.w && y >= h.y && y <= h.y + h.h) return h; } return null; }
async function loadRun(key) {
  if (!key) return null;
  if (!S.runs[key]) { const ent = S.runIndex.find((r) => r.key === key); if (!ent) return null; S.runs[key] = await getJSON(`runs/${ent.file}`); }
  return S.runs[key];
}
async function openTask(key, id, view = true) {
  if (key !== S.runA) { S.runA = key; $("runA").value = key; fillTaskSelect(); }
  const run = S.runs[key];
  S.task = { run: key, id, data: run && run.local ? await readTask(run, id, S.pack.policy.sha256) : null };
  S.sel.call = null; S.sel.thought = null; S.scroll.task = { x: 0, y: 0 };
  $("task").value = id;
  if (view) setView("task");
  request();
}
async function onHit(h) {
  switch (h.t) {
    case "probe": S.sel.probe = { run: h.run, ep: h.ep, i: h.i }; panelProbe(h.run, h.ep, h.i); break;
    case "episode": S.sel.probe = { run: h.run, ep: h.ep, i: -1 }; panelEpisode(h.run, h.ep); break;
    case "call": S.sel.call = { ti: h.ti, ci: h.ci }; S.sel.thought = null; await panelCall(h.ti, h.ci); break;
    case "thought": S.sel.thought = h.ti; panelThought(h.ti); break;
    case "pcell": panelPolicyCell(h.stage, h.kind); break;
    case "pstage": panelPolicyCell(h.stage, "stage_instruction"); break;
    case "hsl": case "hslread": case "stake": S.sel.hsl = h.id; panelHsl(h.id); break;
    case "hsllink": S.sel.hsl = h.id; panelHsl(h.id); setView("hsl"); scrollToHsl(h.id); break;
    case "reader": S.sel.hsl = h.id; panelReader(h.id, h.read, h.reader); break;
    case "scenario": S.sel.hsl = h.thing; panelReader(h.thing, h.read, ((declById(h.thing).decl.reads || []).find((r) => r.id === h.read).readers || [{}])[0].id); break;
    case "actor": panelMarket(h.market); break;
    case "branch": { S.sel.hsl = h.id; const b = declById(h.id).decl.branches.find((x) => x.id === h.branch); panelHsl(h.id, `<h3>branch ${esc(b.id)}</h3><p>${esc(b.says)}</p>`); break; }
    case "case": await gotoCase(h.case); break;
    case "runlink": await gotoRun(h.run); break;
    case "packitem": S.sel.packItem = h.item; await panelPackItem(h.item); break;
    case "string": await panelString(h.key, (h.ref && h.ref.lang) || "en", h.ref && h.ref.src); break;
    case "eco": S.sel.eco = h.id; panelEco(h.id); break;
    case "ecopart": S.sel.eco = h.id; panelEco(h.id, h.part); break;
    case "ecoedge": S.sel.eco = h.from; panelEco(h.from); break;
    case "gomarkets": setView("markets"); break;
    case "market": S.market = h.market; panelMarket(h.market); break;
  }
  request();
}
function scrollToHsl(id) { const L = hslLayout(); const it = L.pos[id]; if (it) { S.scroll.hsl.x = Math.max(0, it._x - 20); S.scroll.hsl.y = Math.max(0, it._y - 80); } }
async function gotoRun(runId) {
  const ent = S.runIndex.find((r) => r.run_id === runId || r.key === runId);
  if (!ent) { side(`<p class="dim">Run ${esc(runId)} has no published summary.</p>`); return; }
  await loadRun(ent.key); S.runA = ent.key; $("runA").value = ent.key; fillTaskSelect(); setView("runs");
}
async function gotoCase(c) {
  const keys = [S.runA, S.runB, ...Object.keys(S.runs), ...S.runIndex.map((r) => r.key)].filter(Boolean);
  for (const k of keys) {
    const run = await loadRun(k);
    const e = run && run.episodes.find((x) => x.case === c);
    if (e) { if (k !== S.runA && k !== S.runB) { S.runA = k; $("runA").value = k; fillTaskSelect(); } S.sel.probe = { run: k, ep: e.tag, i: -1 }; panelEpisode(k, e.tag); setView("runs"); return; }
  }
  side(`<p class="dim">No run here has case ${esc(c)}.</p>`);
}
canvas.addEventListener("click", (ev) => {
  const r = canvas.getBoundingClientRect(), h = hitAt(ev.clientX - r.left, ev.clientY - r.top);
  if (h) onHit(h).catch((e) => { console.warn(e); S.errors.push(String(e)); });
});
canvas.addEventListener("mousemove", (ev) => {
  const r = canvas.getBoundingClientRect(), h = hitAt(ev.clientX - r.left, ev.clientY - r.top), tip = $("tip");
  canvas.style.cursor = h ? "pointer" : "default";
  if (h && h.tip) { tip.textContent = h.tip; tip.style.display = "block"; tip.style.left = Math.min(ev.clientX - r.left + 14, r.width - 300) + "px"; tip.style.top = ev.clientY - r.top + 14 + "px"; }
  else tip.style.display = "none";
});
canvas.addEventListener("mouseleave", () => ($("tip").style.display = "none"));
canvas.addEventListener("wheel", (ev) => {
  const sc = S.scroll[S.view];
  if (ev.shiftKey || Math.abs(ev.deltaX) > Math.abs(ev.deltaY)) sc.x += ev.shiftKey ? ev.deltaY : ev.deltaX; else sc.y += ev.deltaY;
  clampScroll(); request(); ev.preventDefault();
}, { passive: false });
document.addEventListener("click", async (ev) => {
  const a = ev.target.closest("[data-task],[data-call],[data-goto],[data-string],[data-hsl],[data-runlink],[data-pstage],[data-sources]");
  if (!a || !($("side").contains(a) || $("bar").contains(a))) return;
  const d = a.dataset;
  try {
    if (d.task) await openTask(d.run, d.task);
    else if (d.call) { const [ti, ci] = d.call.split(":").map(Number); S.sel.call = { ti, ci }; await panelCall(ti, ci); setView("task"); }
    else if (d.goto) setView(d.goto);
    else if (d.string) await panelString(d.string, d.lang, d.src);
    else if (d.hsl) { S.sel.hsl = d.hsl; panelHsl(d.hsl); setView("hsl"); scrollToHsl(d.hsl); }
    else if (d.runlink) await gotoRun(d.runlink);
    else if (d.pstage) { setView("policy"); panelPolicyCell(d.pstage, "stage_instruction"); }
    else if (d.sources) panelSources();
  } catch (e) { console.warn(e); S.errors.push(String(e)); }
  request();
});
for (const b of document.querySelectorAll("#tabs button")) b.addEventListener("click", () => setView(b.dataset.view));
window.addEventListener("resize", request);
window.addEventListener("keydown", (ev) => { if (!["SELECT", "INPUT"].includes(ev.target.tagName) && ev.key >= "1" && ev.key <= "7") setView(VIEW_IDS[+ev.key - 1]); });

function fillRunSelects() {
  for (const id of ["runA", "runB"]) {
    const sel = $(id);
    sel.innerHTML = "";
    if (id === "runB" || !S.runIndex.length) { const o = document.createElement("option"); o.value = ""; o.textContent = "(none)"; sel.appendChild(o); }
    for (const [k, r] of Object.entries(S.runs)) if (r.local) { const o = document.createElement("option"); o.value = k; o.textContent = r.title; sel.appendChild(o); }
    for (const r of S.runIndex) {
      const o = document.createElement("option"); o.value = r.key;
      o.textContent = `run ${r.run_id || r.key} · ${short(r.engine_commit, 9)} · ${r.cases.length} cases${r.variant_act_draft !== undefined ? ` · act_draft ${r.variant_act_draft}` : ""}`;
      sel.appendChild(o);
    }
  }
  $("runA").value = S.runA || ""; $("runB").value = S.runB || "";
}
function fillTaskSelect() {
  const run = S.runs[S.runA], sel = $("task");
  sel.innerHTML = "";
  $("taskpick").style.display = run && run.local ? "" : "none";
  if (!run || !run.local) return;
  const opt = document.createElement("option"); opt.value = ""; opt.textContent = `(${Object.keys(run.tasks).length} tasks)`; sel.appendChild(opt);
  const ents = Object.entries(run.tasks).sort((a, b) => (a[1].episode + (a[1].started_at || "")).localeCompare(b[1].episode + (b[1].started_at || "")));
  for (const [id, t] of ents) { const o = document.createElement("option"); o.value = id; o.textContent = `${t.episode} · ${t.label || "(no reply)"} · ${t.thoughts}th ${t.calls}c`; sel.appendChild(o); }
  if (S.task && S.task.run === S.runA) sel.value = S.task.id;
}
async function openLocal(files, title) {
  $("status").textContent = "reading your files…";
  const run = await openRun(files, (m) => ($("status").textContent = m || "reading your files…"));
  const key = `local-${++S.localN}`;
  run.key = key;
  const root = (files[0] && files[0].webkitRelativePath || "").split("/")[0];
  run.title = title || `your files${root ? ": " + root : ""} (${Object.keys(run.tasks).length} tasks)`;
  S.runs[key] = run; S.runA = key; S.runB = "";
  fillRunSelects(); fillTaskSelect();
  $("status").textContent = `${run.title}: ${run.digest.calls_with_manifest} calls with a manifest, ${run.digest.failure_count} digest failures`;
  S.sel.probe = null;
  setView("runs");
  side(`<h2>${esc(run.title)}</h2><p>Read in this browser; nothing was uploaded.</p>${kv(Object.entries(run.files).map(([k, v]) => [k, v]))}
    ${kv([["thoughts", run.digest.thoughts], ["tasks", Object.keys(run.tasks).length], ["calls with a manifest", run.digest.calls_with_manifest],
      ["call digests compared", run.digest.call_digests_compared], ["matched", run.digest.matched], ["digest failures", run.digest.failure_count],
      ["policy_sha256", Object.entries(run.policy_sha256).map(([p, n]) => `<span class="mono">${esc(short(p, 12))}</span> ${n}${p === S.pack.policy.sha256 ? ' <span class="pass">the pinned policy</span>' : ""}`).join("<br>")],
      ["trace format", esc(JSON.stringify(run.trace_format))]])}
    ${run.digest.failures.length ? `<h3>digest failures</h3><pre>${esc(run.digest.failures.join("\n"))}</pre>` : ""}${run.errors.length ? `<h3>unread</h3><pre>${esc(run.errors.slice(0, 20).join("\n"))}</pre>` : ""}`);
  return key;
}

// ------------------------------------------------------------------ boot
async function boot() {
  [S.src, S.pack, S.hsl, S.runIndex] = await Promise.all([getJSON("sources.json"), getJSON("pack/pack.json"), getJSON("hsl.json"), getJSON("runs/index.json").catch(() => [])]);
  S.resolver = new Resolver(S.pack, DATA);
  const q = new URLSearchParams(location.search);
  S.runA = q.get("a") || (S.runIndex[0] || {}).key || "";
  S.runB = q.get("b") || "";
  if (S.runA) await loadRun(S.runA);
  if (S.runB) await loadRun(S.runB);
  fillRunSelects(); fillTaskSelect();
  $("runA").addEventListener("change", async (e) => { S.runA = e.target.value; await loadRun(S.runA); fillTaskSelect(); request(); });
  $("runB").addEventListener("change", async (e) => { S.runB = e.target.value; if (S.runB) await loadRun(S.runB); request(); });
  $("task").addEventListener("change", async (e) => { if (e.target.value) await openTask(S.runA, e.target.value); });
  $("pickdir").addEventListener("change", (e) => { if (e.target.files.length) openLocal(e.target.files).catch((x) => { S.errors.push(String(x)); $("status").textContent = "could not read: " + x.message; }); });
  $("pickfiles").addEventListener("change", (e) => { if (e.target.files.length) openLocal(e.target.files).catch((x) => { S.errors.push(String(x)); $("status").textContent = "could not read: " + x.message; }); });
  $("pins").innerHTML = `<a class="link" data-sources="1">agent ${esc(short(S.src.agent.commit, 9))} · RATCHET ${esc(short(S.src.ratchet.commit, 7) || "?")} · holon ${esc(short(S.src.holon.commit, 9))} · contracts ${esc(short(S.src.contracts_origin.commit, 7))}</a>`;
  $("status").textContent = "";
  S.ready = true;
  const v = q.get("view") || "eco";
  S.view = "";
  setView(v);
  if (q.get("market")) { S.market = q.get("market"); panelMarket(S.market); }
}

window.__explorer = {
  get ready() { return S.ready; }, get view() { return S.view; }, get frames() { return S.frames; }, get errors() { return S.errors; },
  setView, request,
  hits: () => hits.map((h) => ({ ...h })),
  state: () => ({ runA: S.runA, runB: S.runB, market: S.market, task: S.task && { run: S.task.run, id: S.task.id, loaded: !!S.task.data }, sel: S.sel }),
  localRun: (key) => { const r = S.runs[key || S.runA]; return r && r.local ? { key: r.key, files: r.files, thoughts: r.digest.thoughts, tasks: Object.keys(r.tasks).length, calls_with_manifest: r.digest.calls_with_manifest,
    call_digests_compared: r.digest.call_digests_compared, matched: r.digest.matched, failure_count: r.digest.failure_count, failures: r.digest.failures.slice(0, 5), episodes: r.episodes.length, policy_sha256: r.policy_sha256 } : null; },
  tasks: () => { const r = S.runs[S.runA]; return r && r.tasks ? Object.entries(r.tasks).map(([id, t]) => ({ id, episode: t.episode, label: t.label, calls: t.calls })) : []; },
  openTask, gotoRun, stats: () => stage.lastFrame,
  selectedCall: () => { const c = selectedCall(); return c && { call_id: c.call_id, stage: c.stage, segments: (c.segments || []).length, shown: (c.segments || []).filter((s) => s.text_state === "shown").length,
    resolved: (c.segments || []).filter((s) => (s.resolved || []).length).length, pending: (c.segments || []).filter((s) => s.resolved === undefined).length, notes: S.resolver.notes.slice() }; },
  sideText: () => $("sidebody").innerText,
};
request();
boot().catch((e) => { $("status").textContent = "failed to load: " + e.message; S.errors.push(String(e)); console.warn(e); });
