// The plan to a milestone as one picture: x is the dependency layer, y the lane. Drawn from buildPath's result
// (path.mjs), so it is computed from the plan in the tree given. One self-contained SVG: no script, no external
// request. Optional: a column of claims that need work (from a delta file), joined to the tasks that cover them.
import fs from "node:fs";
import { RAG, RAG_TINT } from "./taskpic.mjs";
import path from "node:path";

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const uniq = (a) => [...new Set(a)];

// standing -> how it is drawn: lightness first, then a glyph and a border, so greyscale and colour-blind readers see it
export const STYLE = {
  "met": { fill: "#1f4e79", text: "#ffffff", glyph: "✓", dash: "", stroke: "#0b2239" },
  "part done": { fill: "#5b8fc7", text: "#ffffff", glyph: "◐", dash: "", stroke: "#1f4e79" },
  "planned, not run": { fill: "#b9d3ee", text: "#10263d", glyph: "○", dash: "5 3", stroke: "#1f4e79" },
  "not started": { fill: "#eef3f9", text: "#10263d", glyph: "·", dash: "5 3", stroke: "#5b7894" },
  "blocked": { fill: "url(#hatch)", text: "#10263d", glyph: "⊘", dash: "2 3", stroke: "#5b7894" },
  "not re-evaluated": { fill: "#ffffff", text: "#10263d", glyph: "", dash: "1 4", stroke: "#8a9aab" },
};
// a leg's drawn weight: colour and dash by its class, width by the experiments under it (legs.mjs)
export const LEG_STYLE = {
  "thick green": { stroke: RAG.G, fill: RAG_TINT.G, dash: "", base: 5, per: 0.8, rag: "G" },
  "medium green": { stroke: RAG.G, fill: RAG_TINT.G, dash: "", base: 2, per: 0.6, rag: "G" },
  "replayed": { stroke: RAG.P, fill: RAG_TINT.P, dash: "", base: 1.8, per: 0.5, rag: "P" },
  "amber, against": { stroke: RAG.A, fill: RAG_TINT.A, dash: "", base: 1.8, per: 0.4, rag: "A" },
  "amber": { stroke: RAG.A, fill: RAG_TINT.A, dash: "", base: 1.2, per: 0.4, rag: "A" },
  "red": { stroke: RAG.R, fill: RAG_TINT.R, dash: "6 4", base: 1.4, per: 0, rag: "R" },
  "grey": { stroke: "#878787", fill: "#f2f2f2", dash: "1.5 3", base: 1.4, per: 0 },
};
const styleOf = (w) => STYLE[Object.keys(STYLE).find((k) => w.startsWith(k))] || STYLE["not re-evaluated"];

// a lane for each task: named in its Start column, then named after an arrow in its handoffs, then named at all
export function laneOf(v) {
  const lanes = v.lanes;
  const ids = v.all.map((t) => t.id);
  const lane = new Map();
  const idsIn = (s) => (String(s).match(/\b[A-Z]\d+[a-z]?\b/g) || []);
  const expand = (x) => (ids.includes(x) ? [x] : ids.filter((y) => y.replace(/[a-z]$/, "") === x));
  lanes.forEach((l, i) => { for (const x of l.start.flatMap(expand)) if (!lane.has(x)) lane.set(x, i); });
  lanes.forEach((l, i) => { for (const seg of l.handoffs.split("→").slice(1)) for (const x of idsIn(seg.split(/\.\s/)[0]).flatMap(expand)) if (!lane.has(x)) lane.set(x, i); });
  lanes.forEach((l, i) => { for (const x of idsIn(l.handoffs).flatMap(expand)) if (!lane.has(x)) lane.set(x, i); });
  // a part no lane names goes with its task, or with a sibling part
  for (const x of ids) if (!lane.has(x)) { const b = x.replace(/·.*$/, "").replace(/[a-z]$/, ""); if (lane.has(x.replace(/·.*$/, ""))) { lane.set(x, lane.get(x.replace(/·.*$/, ""))); continue; } const sib = ids.find((y) => y !== x && y.replace(/[a-z]$/, "") === b && lane.has(y)); if (lane.has(b)) lane.set(x, lane.get(b)); else if (sib) lane.set(x, lane.get(sib)); }
  return lane;
}

export function picture(v, opts = {}) {
  const tasks = v.all;
  const byId = new Map(tasks.map((t) => [t.id, t]));
  const lanesN = v.lanes.length;
  const laneMap = laneOf(v);
  const laneIdx = (id) => laneMap.has(id) ? laneMap.get(id) : lanesN; // "other" band last
  const bands = [...v.lanes.map((l) => l.name), ...(tasks.some((t) => !laneMap.has(t.id)) ? ["Other"] : [])];
  const nL = v.layers;
  // the claim column, if asked
  const claims = opts.claims || null;
  const W = claims ? 1900 : 1600, left = claims ? 480 : 180, right = 30, top = 92;
  if (claims && claims.legs) claims.items.forEach((c) => { c.verdict = c.verdict || "red"; });
  const colW = (W - left - right) / nL, boxW = Math.min(104, colW - 14), boxH = 38, rowH = 58;
  // cells: (band, layer) -> ids; band height from its fullest cell
  const cell = new Map();
  for (const t of tasks) { const k = `${laneIdx(t.id)}:${t.layer}`; if (!cell.has(k)) cell.set(k, []); cell.get(k).push(t.id); }
  const bandRows = bands.map((_, b) => Math.max(1, ...[...Array(nL).keys()].map((l) => (cell.get(`${b}:${l + 1}`) || []).length)));
  const bandTop = []; let y = top;
  for (let b = 0; b < bands.length; b++) { bandTop.push(y); y += bandRows[b] * rowH + 16; }
  const H0 = y;
  // barycentre sweeps inside each cell
  const pos = new Map();
  const place = () => { for (const [k, ids] of cell) { const [b, l] = k.split(":").map(Number); ids.forEach((id, i) => pos.set(id, { x: left + (l - 1) * colW + (colW - boxW) / 2, y: bandTop[b] + 8 + i * rowH + (bandRows[b] - ids.length) * rowH / 2 })); } };
  place();
  const succ = new Map(); for (const t of tasks) for (const r of t.requires) { if (!succ.has(r)) succ.set(r, []); succ.get(r).push(t.id); }
  for (let s = 0; s < 6; s++) {
    for (const ids of cell.values()) {
      const key = (id) => { const ns = s % 2 === 0 ? byId.get(id).requires : succ.get(id) || []; const ys = ns.filter((n) => pos.has(n)).map((n) => pos.get(n).y); return ys.length ? ys.reduce((a, b) => a + b, 0) / ys.length : pos.get(id).y; };
      const k = new Map(ids.map((id) => [id, key(id)]));
      ids.sort((a, b) => k.get(a) - k.get(b));
    }
    place();
  }
  // chains: the longest chain through each node; heavy if it is the longest or one step short of it
  const ends = new Set(v.milestones.find((m) => m.id === v.target).exits);
  const tail = new Map();
  const tl = (id) => { if (tail.has(id)) return tail.get(id); const ss = (succ.get(id) || []).filter((x) => byId.has(x)); const r = 1 + Math.max(0, ...ss.map(tl)); tail.set(id, r); return r; };
  for (const t of tasks) tl(t.id);
  const through = (id) => byId.get(id).layer + tail.get(id) - 1;
  const edgeLen = (a, b) => byId.get(a).layer + tail.get(b);
  void ends;
  // claims column
  let claimNodes = [], claimTop = 0;
  if (claims) {
    const groups = new Map();
    for (const c of claims.items) {
      const onCanvas = c.tasks.filter((t) => byId.has(t));
      // joined to the first task the delta names that is on the canvas; the others are in its tooltip
      const key = c.verdict === "missing" ? "missing" : onCanvas.length ? (claims.legs ? `${onCanvas[0]}|${c.verdict}${c.identified ? "|id" : ""}` : onCanvas[0]) : c.tasks.length ? "beyond" : "none";
      if (!groups.has(key)) groups.set(key, { key, tasks: onCanvas.length && c.verdict !== "missing" ? [onCanvas[0]] : [], items: [], leg: claims.legs && onCanvas.length ? c.verdict : null, identified: !!c.identified });
      groups.get(key).items.push(c);
    }
    const LO = Object.keys(LEG_STYLE);
    const order = [...groups.values()].filter((g) => g.tasks.length).sort((a, b) => (Math.min(...a.tasks.map((t) => pos.get(t).y)) - Math.min(...b.tasks.map((t) => pos.get(t).y))) || (LO.indexOf(a.leg) - LO.indexOf(b.leg)));
    let cy = top;
    for (const g of order) { const ty = Math.min(...g.tasks.map((t) => pos.get(t).y)); cy = Math.max(cy, ty + 6); claimNodes.push({ ...g, x: 14, y: cy }); cy += claims.legs ? 26 : 30; }
    claimTop = cy + 20;
    for (const k of ["missing", "beyond", "none"]) if (groups.has(k)) { claimNodes.push({ ...groups.get(k), x: 14, y: claimTop, apart: true }); claimTop += 50; }
  }
  const H = Math.max(H0, claimTop) + 150 + (v.proposal ? 24 : 0) + (claims && claims.legs ? 130 : 0);
  const o = [];
  o.push(`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="Helvetica, Arial, sans-serif">`);
  o.push(`<defs><pattern id="hatch" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="7" height="7" fill="#ffffff"/><line x1="0" y1="0" x2="0" y2="7" stroke="#b7c4d1" stroke-width="2.5"/></pattern>`);
  o.push(`<marker id="arr" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="9" markerHeight="9" markerUnits="userSpaceOnUse" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>`);
  o.push(`<rect width="${W}" height="${H}" fill="#ffffff"/>`);
  o.push(`<text x="14" y="26" font-size="18" font-weight="bold" fill="#111">${esc(opts.title || `The plan to ${v.target}: ${v.layers} layers, ${tasks.length} tasks and parts`)}</text>`);
  o.push(`<text x="14" y="46" font-size="12" fill="#333">${esc(opts.subtitle || "")}</text>`);
  // layer header and milestone rules
  for (let l = 1; l <= nL; l++) o.push(`<text x="${left + (l - 0.5) * colW}" y="${top - 10}" font-size="12" text-anchor="middle" fill="#555">${l}</text>`);
  o.push(`<text x="${left - 8}" y="${top - 10}" font-size="12" text-anchor="end" fill="#555">layer</text>`);
  // bands
  bands.forEach((name, b) => {
    const h = bandRows[b] * rowH + 8;
    o.push(`<rect x="${left - 4}" y="${bandTop[b]}" width="${W - left - right + 8}" height="${h}" fill="${b % 2 ? "#f6f8fa" : "#fbfcfd"}" stroke="#e3e8ee"/>`);
    o.push(`<text x="${left - 10}" y="${bandTop[b] + h / 2 + 4}" font-size="12" text-anchor="end" fill="#333">${esc(name)}</text>`);
  });
  for (const m of v.milestones.filter((m) => !m.shownOnly)) {
    const x = left + m.layer * colW - 2;
    o.push(`<line x1="${x}" y1="${top - 26}" x2="${x}" y2="${H0}" stroke="#7a3e9d" stroke-width="1.5" stroke-dasharray="6 4"/>`);
    o.push(`<text x="${x - 4}" y="${top - 30}" font-size="12" text-anchor="end" fill="#7a3e9d" font-weight="bold">${esc(m.id)}</text>`);
  }
  // edges: requires, left to right
  const edges = [];
  for (const t of tasks) for (const r of t.requires) if (pos.has(r)) edges.push([r, t.id]);
  const heavy = (a, b) => edgeLen(a, b) >= nL - 1 && byId.get(b).layer === byId.get(a).layer + 1;
  edges.sort((p, q) => (heavy(...p) ? 1 : 0) - (heavy(...q) ? 1 : 0));
  const addedSet = new Set(v.proposal ? v.proposal.added.map(([r, x]) => `${r}>${x}`) : []);
  // edges the proposal removes, drawn faint red and dotted where both ends are drawn
  if (v.proposal) for (const [a, b] of v.proposal.removed) if (pos.has(a) && pos.has(b)) {
    const pa = pos.get(a), pb = pos.get(b), x1 = pa.x + boxW, y1 = pa.y + boxH / 2, x2 = pb.x, y2 = pb.y + boxH / 2, mx = (x1 + x2) / 2;
    o.push(`<path d="M${x1},${y1} C${mx},${y1} ${mx},${y2} ${x2 - 2},${y2}" fill="none" stroke="#5b3f8c" stroke-width="1.6" stroke-opacity="0.6" stroke-dasharray="2 4"/>`);
  }
  for (const [a, b] of edges) {
    const pa = pos.get(a), pb = pos.get(b);
    const x1 = pa.x + boxW, y1 = pa.y + boxH / 2, x2 = pb.x, y2 = pb.y + boxH / 2, mx = (x1 + x2) / 2;
    const span = byId.get(b).layer - byId.get(a).layer;
    const crit = heavy(a, b) && edgeLen(a, b) === nL, near = heavy(a, b) && !crit;
    const sw = crit ? 3.6 : near ? 2.2 : 1, op = crit ? 0.95 : near ? 0.75 : span > 1 ? 0.18 : 0.45, col = crit ? "#111111" : near ? "#333333" : "#5b6b7b";
    const prop = addedSet.has(`${a}>${b}`);
    o.push(`<path d="M${x1},${y1} C${mx},${y1} ${mx},${y2} ${x2 - 2},${y2}" fill="none" stroke="${prop ? "#2166ac" : col}" stroke-width="${prop ? Math.max(sw, 1.8) : sw}" stroke-opacity="${prop ? 0.9 : op}"${prop ? ' stroke-dasharray="7 3"' : ""}${crit || near ? ' marker-end="url(#arr)"' : ""}/>`);
  }
  // nodes
  for (const t of tasks) {
    const p = pos.get(t.id), s = styleOf(t.standing.words), onChain = through(t.id) >= nL - 1;
    const words = String(t.title || "").replace(/[`*]/g, "").replace(/\([^)]*\)/g, "").split(/\s+/).filter(Boolean).slice(0, 4).join(" ");
    const sub = words.length > 15 ? words.slice(0, 14) + "…" : words;
    o.push(`<g><title>${esc(`${t.id}: ${t.title}\nstanding: ${t.standing.words}\nneeds: ${t.requires.join(", ") || "nothing"}\nstatements tied: ${t.graph.statements}`)}</title>`);
    o.push(`<rect x="${p.x}" y="${p.y}" width="${boxW}" height="${boxH}" rx="5" fill="${s.fill}" stroke="${onChain ? "#111" : s.stroke}" stroke-width="${through(t.id) === nL ? 3 : onChain ? 2 : 1.2}"${s.dash ? ` stroke-dasharray="${s.dash}"` : ""}/>`);
    if (/^part done/.test(t.standing.words)) o.push(`<rect x="${p.x + 3}" y="${p.y + 3}" width="${boxW - 6}" height="${boxH - 6}" rx="3" fill="none" stroke="#ffffff" stroke-width="1.2"/>`);
    o.push(`<text x="${p.x + 6}" y="${p.y + 15}" font-size="13" font-weight="bold" fill="${s.text}">${esc(t.id)}</text>`);
    o.push(`<text x="${p.x + boxW - 6}" y="${p.y + 15}" font-size="13" text-anchor="end" fill="${s.text}">${esc(s.glyph)}</text>`);
    o.push(`<text x="${p.x + 6}" y="${p.y + 31}" font-size="11" fill="${s.text}">${esc(sub)}</text>`);
    const n = t.graph.statements, dots = n === 0 ? 0 : n < 10 ? 1 : 2;
    for (let i = 0; i < dots; i++) o.push(`<circle cx="${p.x + boxW / 2 - (dots - 1) * 4 + i * 8}" cy="${p.y + boxH + 6}" r="2.6" fill="#333"/>`);
    o.push(`</g>`);
  }
  // claims
  for (const g of claimNodes) {
    const n = g.items.length, label = g.apart ? (g.key === "missing" ? `MISSING: no task covers these (${n})` : g.key === "beyond" ? `tied to tasks beyond ${v.target} (${n})` : `no task named (${n})`) : `${n} claim${n > 1 ? "s" : ""} (${uniq(g.items.map((c) => c.verdict)).join(", ")}) → ${g.tasks.join(", ")}`;
    const kinds = uniq(g.items.map((c) => c.verdict)).join(", ");
    const w = 270, h = g.apart ? 40 : 24;
    o.push(`<g><title>${esc(g.items.map((c) => `line ${c.line} [${c.verdict}, ${c.class}; tasks ${c.tasks.join(", ") || "none"}]: ${c.claim}`).join("\n"))}</title>`);
    const ls = g.leg ? LEG_STYLE[g.leg] : null;
    const lw = ls ? ls.base + ls.per * Math.max(...g.items.map((c) => c.width || 1)) : 1;
    if (ls) o.push(`<rect${ls.rag ? ` data-s="${ls.rag}"` : ""} x="${g.x}" y="${g.y}" width="${w}" height="${h}" rx="4" fill="${ls.fill}" stroke="${ls.stroke}" stroke-width="${Math.min(3, lw)}"${ls.dash ? ` stroke-dasharray="${ls.dash}"` : ""}/>`);
    else o.push(`<rect x="${g.x}" y="${g.y}" width="${w}" height="${h}" rx="4" fill="${g.key === "missing" ? "#ece6f5" : "#f4f4f6"}" stroke="${g.key === "missing" ? "#5b3f8c" : "#555555"}" stroke-width="${g.key === "missing" ? 2 : 1}"${g.apart ? ' stroke-dasharray="5 3"' : ""}/>`);
    o.push(`<text x="${g.x + 6}" y="${g.y + 16}" font-size="12" fill="#222">${esc(label)}</text>`);
    if (g.identified) o.push(`<rect x="${g.x + w - 30}" y="${g.y + 4}" width="24" height="16" rx="3" fill="#ffffff" stroke="#5b3f8c"/><text x="${g.x + w - 18}" y="${g.y + 16}" font-size="11" font-weight="bold" text-anchor="middle" fill="#5b3f8c">id</text>`);
    if (g.apart) o.push(`<text x="${g.x + 6}" y="${g.y + 32}" font-size="11" fill="#555">${esc(g.items.slice(0, 3).map((c) => `l.${c.line}`).join(", ") + (n > 3 ? " …" : ""))} (${esc(kinds)})</text>`);
    o.push(`</g>`);
    for (const t of g.tasks) { const p = pos.get(t); o.push(`<path${ls && ls.rag ? ` data-s="${ls.rag}"` : ""} d="M${g.x + w},${g.y + h / 2} C${(g.x + w + p.x) / 2},${g.y + h / 2} ${(g.x + w + p.x) / 2},${p.y + boxH / 2} ${p.x},${p.y + boxH / 2}" fill="none" stroke="${ls ? ls.stroke : "#b8860b"}" stroke-width="${lw}" stroke-opacity="${ls ? (/green/.test(g.leg) ? 0.85 : 0.6) : 0.45}"${ls && ls.dash ? ` stroke-dasharray="${ls.dash}"` : ""}/>`); }
  }
  // legend, bottom left
  let lx = 14, ly = H - 120 - (claims && claims.legs ? 130 : 0);
  if (claims && claims.legs) {
    o.push(`<text x="${lx}" y="${ly}" font-size="12" font-weight="bold" fill="#111">Legs: each claim on the route, joined to its task, drawn by what is consolidated under it (fixed rules, computed; line width = different experiments, capped)</text>`);
    (claims.rules || []).forEach(([k, r], i) => { const st = LEG_STYLE[k] || LEG_STYLE["thick green"], yy = ly + 18 + i * 17, ds = st.rag ? ` data-s="${st.rag}"` : "";
      if (!LEG_STYLE[k]) o.push(`<rect x="${lx + 50}" y="${yy - 12}" width="22" height="14" rx="3" fill="#fff" stroke="#5b3f8c"/><text x="${lx + 61}" y="${yy - 1}" font-size="10" font-weight="bold" text-anchor="middle" fill="#5b3f8c">id</text>`); o.push(`<line${ds} x1="${lx}" y1="${yy - 4}" x2="${lx + 46}" y2="${yy - 4}" stroke="${st.stroke}" stroke-width="${st.base + st.per * 2}"${st.dash ? ` stroke-dasharray="${st.dash}"` : ""}/><text x="${lx + (LEG_STYLE[k] ? 54 : 78)}" y="${yy}" font-size="12" fill="#222">${esc(`${k}: ${r}`)}</text>`); });
    ly += 130;
  }
  o.push(`<text x="${lx}" y="${ly}" font-size="12" font-weight="bold" fill="#111">Standing (re-evaluation record, else the plan's row)</text>`);
  Object.entries(STYLE).forEach(([k, s], i) => {
    const x = lx + i * 190, yy = ly + 10;
    o.push(`<rect x="${x}" y="${yy}" width="34" height="22" rx="4" fill="${s.fill}" stroke="${s.stroke}"${s.dash ? ` stroke-dasharray="${s.dash}"` : ""}/><text x="${x + 17}" y="${yy + 16}" font-size="13" text-anchor="middle" fill="${s.text}">${esc(s.glyph)}</text><text x="${x + 40}" y="${yy + 16}" font-size="12" fill="#222">${esc(k)}</text>`);
  });
  ly += 50;
  o.push(`<line x1="${lx}" y1="${ly}" x2="${lx + 40}" y2="${ly}" stroke="#111" stroke-width="3.6"/><text x="${lx + 48}" y="${ly + 4}" font-size="12" fill="#222">on a longest chain (${nL} layers)</text>`);
  o.push(`<line x1="${lx + 250}" y1="${ly}" x2="${lx + 290}" y2="${ly}" stroke="#333" stroke-width="2.2"/><text x="${lx + 298}" y="${ly + 4}" font-size="12" fill="#222">one step shorter</text>`);
  o.push(`<line x1="${lx + 440}" y1="${ly}" x2="${lx + 480}" y2="${ly}" stroke="#5b6b7b" stroke-width="1" stroke-opacity="0.45"/><text x="${lx + 488}" y="${ly + 4}" font-size="12" fill="#222">requires (faint: skips layers)</text>`);
  o.push(`<circle cx="${lx + 720}" cy="${ly}" r="2.6" fill="#333"/><text x="${lx + 728}" y="${ly + 4}" font-size="12" fill="#222">1–9 statements tied</text><circle cx="${lx + 870}" cy="${ly}" r="2.6" fill="#333"/><circle cx="${lx + 878}" cy="${ly}" r="2.6" fill="#333"/><text x="${lx + 886}" y="${ly + 4}" font-size="12" fill="#222">10 or more</text>`);
  o.push(`<line x1="${lx + 1000}" y1="${ly}" x2="${lx + 1030}" y2="${ly}" stroke="#7a3e9d" stroke-width="1.5" stroke-dasharray="6 4"/><text x="${lx + 1036}" y="${ly + 4}" font-size="12" fill="#222">layer a milestone is reached at</text>`);
  if (v.proposal) {
    ly += 24;
    o.push(`<line x1="${lx}" y1="${ly}" x2="${lx + 40}" y2="${ly}" stroke="#2166ac" stroke-width="1.8" stroke-dasharray="7 3"/><text x="${lx + 48}" y="${ly + 4}" font-size="12" fill="#222">an edge the proposal adds (${v.proposal.added.length})</text>`);
    o.push(`<line x1="${lx + 300}" y1="${ly}" x2="${lx + 340}" y2="${ly}" stroke="#5b3f8c" stroke-width="1.6" stroke-dasharray="2 4"/><text x="${lx + 348}" y="${ly + 4}" font-size="12" fill="#222">an edge of the tree's table the proposal removes (${v.proposal.removed.length})</text>`);
    o.push(`<text x="${lx + 720}" y="${ly + 4}" font-size="12" font-weight="bold" fill="#2166ac">${esc(`A proposal from ${v.proposal.source || "an overrides file"}, not the tree's plan: ${v.proposal.treeLayers} layers as the tree has it, ${v.layers} with it.`)}</text>`);
  }
  o.push(`<text x="${lx}" y="${ly + 30}" font-size="11" fill="#555">${esc(opts.foot || "")}</text>`);
  o.push(`</svg>`);
  return { svg: o.join("\n"), lanes: Object.fromEntries(tasks.map((t) => [t.id, bands[laneIdx(t.id)]])), height: H, width: W };
}

// the claims that need work, from a delta file joined to an evaluation file by line and words
export function claimsFrom(forward, cfg) {
  const d = path.resolve(forward, cfg.delta || "steelman_gantt_delta.json"), e = path.resolve(forward, cfg.evaluation || "steelman_evaluation.json");
  if (!fs.existsSync(d)) return null;
  const delta = JSON.parse(fs.readFileSync(d, "utf8"));
  const evals = fs.existsSync(e) ? JSON.parse(fs.readFileSync(e, "utf8")) : [];
  const lb = (t) => { const m = evals.find((x) => x.line === t.line && x.claim === t.claim); return m ? !!m.load_bearing : null; };
  const items = delta.ties.filter((t) => t.needs_work && ["covered", "mislocated", "missing"].includes(t.verdict) && lb(t) !== false)
    .map((t) => ({ line: t.line, claim: t.claim, class: t.class, verdict: t.verdict, tasks: t.tasks.filter((x) => /^[A-Z]\d+[a-z]?$/.test(x)) }));
  return { items, source: path.basename(d) };
}

export function writePicture(file, svg, title) {
  fs.writeFileSync(file, svg);
  const html = file.replace(/\.svg$/i, "") + ".html";
  fs.writeFileSync(html, `<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8"><title>${esc(title)}</title><style>body{margin:0;background:#fff}img{display:block;max-width:100%;height:auto}</style></head><body>${svg}</body></html>\n`);
  return html;
}
