// The path to a milestone, computed from a plan file (GANTT.md) in the tree given. Everything is read from
// the plan's own tables by code: the milestone table, every task row with its lettered parts and its Requires
// column, the lanes table, and the plan's "common read", "final cone join" and "startable now" lines.
// It computes dependency layers (what can run at the same time), the critical chain (the longest chain of
// requirements, which sets the number of layers), and the layer at which each milestone can be reached.
// Beside each task it puts what other records say: a standing from a re-evaluation record or from the plan's
// own row, the statements tied to it, comparisons met (at most) and missed, and what waits for a person.
// It ranks nothing and judges nothing. Names of the plan's special lines are config (path in config.json).
import fs from "node:fs";
import { taskIndex, tiedStatements } from "./task.mjs";
import path from "node:path";
import { execFileSync } from "node:child_process";

const git = (dir, args) => { try { return execFileSync("git", ["-C", dir, ...args], { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }).trim(); } catch { return null; } };
const uniq = (a) => [...new Set(a)];
// a task id; the letters are the plan's (config path.id_letters), A-G by default
let ID = "[A-G]\\d+[a-z]?";
export const setIdLetters = (letters) => { if (letters) ID = `[${letters}]\\d+[a-z]?`; };
const idRe = () => new RegExp(`\\b(${ID})(?:\\s*[–-]\\s*(${ID}))?\\b`, "g");
const byId = (a, b) => { const p = (x) => [x[0], Number(/\d+/.exec(x)[0]), x.replace(/^[A-Z]\d+/, "")]; const [x, y] = [p(a), p(b)]; return x[0] < y[0] ? -1 : x[0] > y[0] ? 1 : x[1] - y[1] || (x[2] < y[2] ? -1 : x[2] > y[2] ? 1 : 0); };

// ids in a piece of text, with ranges (A1–A8) expanded
export function idsIn(text) {
  const out = [];
  for (const m of String(text).matchAll(idRe())) {
    if (!m[2]) { out.push(m[1]); continue; }
    const a = /^([A-Z])(\d+)$/.exec(m[1]), b = /^([A-Z])(\d+)$/.exec(m[2]);
    if (a && b && a[1] === b[1]) for (let i = Number(a[2]); i <= Number(b[2]); i++) out.push(a[1] + i);
    else out.push(m[1], m[2]);
  }
  return out;
}

// a table row's cells; a bar inside a code span (`|R_s|`) or escaped (\|) is part of the cell, not a border
export const cells = (l) => { const out = []; let cur = "", code = false; for (let i = 0; i < l.length; i++) { const c = l[i]; if (c === "\\" && l[i + 1] === "|") { cur += "|"; i++; continue; } if (c === "`") code = !code; if (c === "|" && !code) { out.push(cur); cur = ""; continue; } cur += c; } out.push(cur); return (code ? l.split("|") : out).slice(1, -1).map((x) => x.trim()); };

// ------------------------------------------------------------------ parsing

export function parsePlan(text, cfg = {}) {
  const lines = text.split("\n");
  const plan = { milestones: [], rows: [], lanes: [], warnings: [], notes: [], special: {} };
  let header = null;
  for (let i = 0; i < lines.length; i++) {
    const l = lines[i];
    if (!/^\|/.test(l)) { header = null; continue; }
    const c = cells(l);
    if (!header) { header = c.map((x) => x.toLowerCase()); continue; }
    if (c.every((x) => /^:?-+:?$/.test(x))) continue;
    const col = (name) => header.findIndex((h) => h.startsWith(name));
    if (col("milestone") === 0) {
      const m = /^(M\d+)\s*·?\s*(.*)$/.exec(c[0]);
      if (m) plan.milestones.push({ id: m[1], title: m[2], total: Number(c[1]) || null, adds: c[2] || "", evidence: c[3] || "", line: i + 1 });
    } else if (col("lane") === 0 && col("start") > 0) {
      plan.lanes.push({ name: c[0], count: Number(c[1]) || null, start: c[col("start")] || "", handoffs: c[col("handoff")] || "", line: i + 1 });
    } else if ((col("tasks") === 0 || col("task") === 0) && col("requires") > 0) {
      const req = c[col("requires")] || "", deliv = c[col("deliverable")] || "";
      const sm = /\*\*(Not started|Blocked|Part done|Planned, not run|Met|Done|Under way)[.:]?\*\*/i.exec(deliv);
      plan.rows.push({ tasks: c[0], requires: req, title: deliv.replace(/\*\*.*$/, "").trim(), standing: sm ? sm[1].toLowerCase() : null, line: i + 1 });
    }
  }
  const full = lines.join("\n");
  const para = (re) => { const i = lines.findIndex((l) => re.test(l)); if (i < 0) return null; let j = i; const out = [lines[i]]; while (lines[j + 1] && lines[j + 1].trim() && !/^\*\*[A-Z]/.test(lines[j + 1]) && !/^[|#]/.test(lines[j + 1])) out.push(lines[++j]); return { text: out.join(" "), line: i + 1 }; };
  plan.special.commonRead = para(new RegExp(cfg.common_read || "\\*\\*Common read =", "i"));
  plan.special.finalJoin = para(new RegExp(cfg.final_join || "\\*\\*Final cone join", "i"));
  plan.special.startable = para(new RegExp(cfg.startable || "\\*\\*(First runs, each startable now|Startable now)", "i"));
  plan.special.whereStands = para(/\*\*Where M\d stands/i);
  return plan;
}

// split "A, B and C" into items
const items = (s) => String(s).split(/,|\band\b|\+/).map((x) => x.trim()).filter(Boolean);

export function buildPlan(plan, cfg = {}) {
  const warnings = [];
  const node = new Map(); // id -> {id, requires:Set, conditional:[], title, standing, line, rowTasks}
  const ensure = (id) => { if (!node.has(id)) node.set(id, { id, requires: new Set(), conditional: [], notes: [], title: "", standing: null, line: null, own: false }); return node.get(id); };
  // the common read's members, from its own line
  const cr = plan.special.commonRead ? /=\s*([^*]*)\*\*/.exec(plan.special.commonRead.text) : null;
  const commonRead = cr ? idsIn(cr[1]) : [];
  const reqIds = (seg, forId) => {
    const out = [], cond = [], notes = [];
    for (const part of String(seg).split(";")) {
      const conditional = /\bfor the\b|\bbranch\b|\bif\b/i.test(part);
      for (const it of items(part)) {
        if (/^common read$/i.test(it)) { out.push("common read"); continue; }
        const as = /\(as ([A-Z]\d+[a-z]?)\)/.exec(it);
        const ids = as ? [as[1]] : idsIn(it);
        if (/'s\b/.test(it) && ids.length) notes.push(`${forId} requires "${it}": read as ${ids.join(", ")}`);
        (conditional ? cond : out).push(...ids);
      }
    }
    return { ids: out, cond, notes };
  };
  for (const r of plan.rows) {
    const segs = r.tasks.split("→").map((s) => idsIn(s));
    const reqSegs = r.requires.split("→");
    const all = segs.flat();
    // "A, B; C" in Requires with as many parts as tasks: one part each
    const semi = r.requires.split(";");
    const perMember = segs.length === 1 && segs[0].length > 1 && semi.length === segs[0].length;
    segs.forEach((seg, k) => {
      for (let j = 0; j < seg.length; j++) {
        const n = ensure(seg[j]);
        n.own = true; n.title = r.title; n.line = r.line; n.rowTasks = r.tasks; n.standingRow = r.standing;
        const src = perMember ? semi[j] : reqSegs[k] ?? "";
        // "Per result; for M4, A8 and B5, …": the row's own words. The check starts on what exists; its later
        // milestone's part is its own node, "F8·M4", requiring what the words name
        const pr = /^\s*Per result\b[;,]?\s*(?:for\s+(M\d)\s*,?\s*(.*))?$/i.exec(src);
        if (pr) {
          n.perResult = { milestone: pr[1] || null, text: src.trim() };
          if (pr[1] && pr[2]) {
            const part = ensure(`${seg[j]}·${pr[1]}`);
            part.own = true; part.title = `${seg[j]}'s ${pr[1]} part: ${r.title}`; part.line = r.line; part.standingRow = r.standing; part.perResultOf = seg[j]; part.perResultMilestone = pr[1];
            const q = reqIds(pr[2], part.id); q.ids.forEach((x) => part.requires.add(x)); part.conditional.push(...q.cond);
          }
          continue;
        }
        if (src.trim() && !/^[—-]$/.test(src.trim())) {
          const q = reqIds(src, seg[j]);
          q.ids.forEach((x) => n.requires.add(x)); n.conditional.push(...q.cond); n.notes.push(...q.notes);
        }
        if (k > 0) for (const p of segs[k - 1]) n.requires.add(p);
      }
    });
    void all;
  }
  // lettered parts: X1a, X1b belong to X1
  const ids = [...node.keys()];
  const partsOf = new Map();
  for (const id of ids) { const m = /^([A-Z]\d+)([a-z])$/.exec(id); if (m) { if (!partsOf.has(m[1])) partsOf.set(m[1], []); partsOf.get(m[1]).push(id); } }
  // a parent with a row of its own also needs its parts
  for (const [p, parts] of partsOf) if (node.has(p)) for (const x of parts) if (x !== p && !node.get(x).requires.has(p)) node.get(p).requires.add(x);
  // resolve requirement names to nodes
  const resolve = (id, from) => {
    if (id === "common read") return commonRead.flatMap((x) => resolve(x, "the common read"));
    if (node.has(id) && node.get(id).own) return [id];
    if (partsOf.has(id)) return partsOf.get(id);
    const m = /^([A-Z]\d+)[a-z]$/.exec(id);
    if (m && node.has(m[1])) return [m[1]];
    warnings.push(`${from} requires ${id}, which has no row and no lettered parts`);
    return [];
  };
  for (const n of node.values()) n.req = uniq([...n.requires].flatMap((x) => resolve(x, n.id))).filter((x) => x !== n.id);
  // milestones: base ids expand to their parts, except parts a milestone's own text assigns
  const assigned = new Map();
  for (const m of plan.milestones) for (const s of m.evidence.matchAll(/parts? ([A-Z]\d+[a-z][^.]*)/g)) for (const x of idsIn(s[1])) assigned.set(x, m.id);
  const expand = (id, mid) => {
    if (partsOf.has(id)) return [...(node.has(id) && node.get(id).own ? [id] : []), ...partsOf.get(id).filter((x) => !assigned.has(x) || assigned.get(x) === mid)];
    if (node.has(id)) return [id];
    warnings.push(`${mid} adds ${id}, which has no row and no lettered parts`);
    return [];
  };
  const ms = plan.milestones.map((m) => {
    const own = uniq([...idsIn(m.adds).flatMap((x) => expand(x, m.id)), ...[...assigned].filter(([, v]) => v === m.id).map(([k]) => k)]);
    return { ...m, own };
  });
  for (const n of node.values()) if (n.perResultOf) { const m = ms.find((x) => x.id === n.perResultMilestone); if (m && !m.own.includes(n.id)) m.own.push(n.id); }
  let cum = [];
  for (const m of ms) { cum = uniq([...cum, ...m.own]); m.cumulative = cum; }
  return { node, partsOf, commonRead, milestones: ms, warnings, assigned };
}

// layers over the closure of a target set; cycles are reported, not followed
export function layers(P, target) {
  const { node } = P;
  const closure = new Set();
  const stack = [...target];
  while (stack.length) { const x = stack.pop(); if (closure.has(x) || !node.has(x)) continue; closure.add(x); stack.push(...node.get(x).req); }
  const layer = new Map(), state = new Map(), cycles = [];
  const visit = (x, trail) => {
    if (state.get(x) === 2) return layer.get(x);
    if (state.get(x) === 1) { cycles.push([...trail.slice(trail.indexOf(x)), x]); return 0; }
    state.set(x, 1);
    let L = 1;
    for (const r of node.get(x).req) if (node.has(r)) L = Math.max(L, visit(r, [...trail, x]) + 1);
    state.set(x, 2); layer.set(x, L);
    return L;
  };
  for (const x of [...closure].sort(byId)) visit(x, []);
  const n = Math.max(0, ...[...closure].map((x) => layer.get(x)));
  const byLayer = Array.from({ length: n }, (_, i) => [...closure].filter((x) => layer.get(x) === i + 1).sort(byId));
  return { closure, layer, byLayer, n, cycles: uniq(cycles.map((c) => c.join(" → "))) };
}

// every longest chain into the given end nodes, each a list from layer 1
export function chains(P, Ly, ends, limit = 50) {
  const out = [];
  const back = (x, acc) => {
    if (out.length >= limit) return;
    const L = Ly.layer.get(x);
    if (L === 1) { out.push([x, ...acc]); return; }
    for (const r of P.node.get(x).req.filter((r) => Ly.layer.get(r) === L - 1).sort(byId)) back(r, [x, ...acc]);
  };
  for (const e of ends) back(e, []);
  return out;
}

// ------------------------------------------------------------------ the view

// proposed Requires edges beside the tree's own: nodes to add, and per change edges to add, remove or narrow
export function applyOverrides(P, ov) {
  const applied = [], failed = [], added = [], removed = [];
  for (const n of ov.nodes || []) if (!P.node.has(n.id)) P.node.set(n.id, { id: n.id, req: (n.requires || []).slice(), requires: new Set(), conditional: [], notes: [], title: n.title || "", own: true, proposed: true });
  const has = (r, x) => P.node.has(x) && P.node.get(x).req.includes(r);
  const rm = (r, x, why) => { if (!has(r, x)) { failed.push(`${r} → ${x} is not in the table (${why})`); return; } P.node.get(x).req = P.node.get(x).req.filter((q) => q !== r); removed.push([r, x]); };
  const add = (r, x, why) => { if (!P.node.has(x) || !P.node.has(r)) { failed.push(`${r} → ${x}: no row for ${P.node.has(x) ? r : x} (${why})`); return; } if (!has(r, x)) { P.node.get(x).req.push(r); added.push([r, x]); } };
  for (const c of ov.changes || []) {
    for (const [r, x] of c.remove || []) rm(r, x, c.why);
    if (c.narrow) for (const x of c.narrow.for) if (has(c.narrow.from, x)) { rm(c.narrow.from, x, c.why); add(c.narrow.to, x, c.why); }
    for (const [r, x] of c.add || []) add(r, x, c.why);
    applied.push(c.why);
  }
  return { source: ov.source || null, about: ov.about || null, applied, failed, added, removed };
}

export function buildPath({ tree, ix, config, forward, milestone, overrides = null, planTree = null, runs = null }) {
  const cfg = config.path || {};
  setIdLetters(cfg.id_letters);
  const file = path.join(planTree || tree, cfg.plan || "GANTT.md");
  if (!fs.existsSync(file)) return { tree, missing: cfg.plan || "GANTT.md" };
  const plan = parsePlan(fs.readFileSync(file, "utf8"), cfg);
  const P = buildPlan(plan, cfg);
  const target = milestone || cfg.target || "M4";
  let proposal = null;
  if (overrides) {
    const tm0 = P.milestones.find((m) => m.id === target);
    const before = tm0 ? layers(P, tm0.cumulative) : null;
    const baseReq = new Map([...P.node].map(([k, n]) => [k, n.req.slice()]));
    proposal = applyOverrides(P, overrides);
    proposal.treeLayers = before ? before.n : null;
    proposal.treeReq = baseReq;
    // a node the proposal adds enters every milestone that needs a node requiring it
    if (tm0) for (const n of P.node.values()) if (n.proposed) for (const m of P.milestones) if (!m.cumulative.includes(n.id) && [...P.node.values()].some((x) => x.req.includes(n.id) && m.cumulative.includes(x.id))) m.cumulative.push(n.id);
  }
  const tm = P.milestones.find((m) => m.id === target);
  if (!tm) return { tree, missing: `milestone ${target}` };
  const Ly = layers(P, tm.cumulative);
  const atEnd = tm.cumulative.filter((x) => Ly.layer.get(x) === Ly.n).sort(byId);
  const chainsAll = chains(P, Ly, atEnd);
  const critical = chainsAll[0] || [];
  // standings: a re-evaluation record, then the plan's own row
  const m = ix ? ix.m : null;
  const reevalPath = cfg.reevaluation && forward ? path.resolve(forward, cfg.reevaluation) : null;
  const reeval = reevalPath && fs.existsSync(reevalPath) ? JSON.parse(fs.readFileSync(reevalPath, "utf8")) : [];
  const reevalDate = reevalPath ? git(path.dirname(reevalPath), ["log", "-1", "--format=%cs", "--", path.basename(reevalPath)]) : null;
  const rmap = new Map(reeval.map((r) => [r.task, r]));
  const standingOf = (id) => {
    const base = id.replace(/·.*$/, "");
    const own = rmap.get(id) || (base !== id ? rmap.get(base) : null), parent = rmap.get(base.replace(/[a-z]$/, ""));
    const row = P.node.get(id) && P.node.get(id).standingRow;
    const r = own ? { standing: own.standing, source: `${cfg.reevaluation} ${reevalDate || ""}`.trim() } : parent && parent.task !== id ? { standing: parent.standing, source: `${cfg.reevaluation}, task ${parent.task}`, inherited: true } : null;
    // a run of a frozen stake (runs.mjs) is the task's standing in every view; it is not met
    const rw = runs && runs.words(id);
    if (rw) return { reeval: r, row, run: true, words: rw, differ: null };
    return { reeval: r, row, words: r ? r.standing + (r.inherited ? ` (${parent.task}'s)` : "") : row ? `${row} (plan row)` : "not re-evaluated", differ: r && row && r.standing !== row && !r.inherited ? `re-evaluation ${r.standing}, plan row ${row}` : null };
  };
  const TI = m ? taskIndex(m) : null;
  const graphOf = (ids) => {
    let st = 0, met = 0, missed = 0, waits = 0, forward = 0;
    if (TI) for (const id of ids) { const x = tiedStatements(m, id, TI); forward += x.viaExperiment.length; st += x.viaExperiment.length; }
    for (const id of ids) {
      if (!ix) continue;
      const uses = ix.inn.get(`task:${id}`) || [];
      const stmts = uniq(uses.map((e) => e.from));
      st += stmts.length;
      for (const s of stmts) { const c = m.chains[s]; if (!c) continue; for (const k of c.comparisons) { if (k.match === "met") met++; if (k.match === "missed") missed++; } if (c.disputed.length) waits++; }
      waits += (m._g.disputed.byTask.get(id) || []).length;
    }
    return { statements: st, met, missed, waits, inForwardPlans: forward };
  };
  const task = (id) => ({ id, layer: Ly.layer.get(id), perResult: P.node.get(id).perResult || null, perResultOf: P.node.get(id).perResultOf || null, requires: P.node.get(id).req.slice().sort(byId), conditional: P.node.get(id).conditional, title: P.node.get(id).title, line: P.node.get(id).line, standing: standingOf(id), graph: graphOf([id]) });
  const layersOut = Ly.byLayer.map((ids, i) => {
    const sc = {};
    for (const id of ids) { const st = standingOf(id); const s = st.run ? (/^proved/.test(st.words) ? "proved" : "run") : st.words.replace(/ \(.*\)$/, ""); sc[s] = (sc[s] || 0) + 1; }
    return { layer: i + 1, tasks: ids, standings: sc, graph: graphOf(ids) };
  });
  // milestones: the layer each is reached at, and its exits. A task added at one milestone that needs a task
  // first added at a later one (a check applied per result, as F10c needs B16) is shown apart: "reaches past".
  const firstMs = new Map();
  for (const x of P.milestones) for (const t of x.cumulative) if (!firstMs.has(t)) firstMs.set(t, P.milestones.indexOf(x));
  const needsLater = (t) => { const k = firstMs.get(t); const seen = new Set(); const st = [...P.node.get(t).req]; while (st.length) { const y = st.pop(); if (seen.has(y) || !P.node.has(y)) continue; seen.add(y); if ((firstMs.get(y) ?? -1) > k) return y; st.push(...P.node.get(y).req); } return null; };
  const msOut = P.milestones.map((x) => {
    const k = P.milestones.indexOf(x);
    if (k > P.milestones.indexOf(tm)) return { id: x.id, title: x.title, total: x.total, nodes: x.cumulative.length, shownOnly: true, added: x.own };
    const layerOf = (t) => Ly.layer.get(t) || layers(P, [t]).n;
    const own = x.cumulative.filter((t) => !needsLater(t) || firstMs.get(needsLater(t)) <= k);
    const past = x.cumulative.filter((t) => !own.includes(t)).sort(byId);
    const L = Math.max(0, ...own.map(layerOf));
    const LA = Math.max(0, ...x.cumulative.map(layerOf));
    return { id: x.id, title: x.title, total: x.total, nodes: x.cumulative.length, added: x.own, layer: L, exits: own.filter((t) => layerOf(t) === L).sort(byId),
      past: past.map((t) => `${t} (needs ${needsLater(t)})`), layerAll: LA,
      addedLayer: Math.max(0, ...x.own.map(layerOf)), addedExits: x.own.filter((t) => layerOf(t) === Math.max(0, ...x.own.map(layerOf))).sort(byId), exitsAll: x.cumulative.filter((t) => layerOf(t) === LA).sort(byId) };
  });
  // startable and under way, computed, against the plan's own lists
  const met = (id) => { if (runs && runs.isMet && runs.isMet(id)) return true; const s = standingOf(id); return s.reeval && !s.reeval.inherited && /^(met|done)$/.test(s.reeval.standing); };
  const going = (id) => { const s = standingOf(id); const w = s.reeval && !s.reeval.inherited ? s.reeval.standing : s.row; return w && /part done|planned|under way/.test(w); };
  const isRun = (id) => !!(runs && runs.isRun(id));
  const startable = [...Ly.closure].filter((id) => !met(id) && !isRun(id) && P.node.get(id).req.every((r) => met(r) || isRun(r))).sort(byId);
  const ahead = [...Ly.closure].filter((id) => going(id) && !P.node.get(id).req.every(met)).sort(byId);
  const said = { startable: [], underWay: [], ahead: [] };
  if (plan.special.startable) {
    const t = plan.special.startable.text.replace(/\*\*[^*]*\*\*/, (h) => h.replace(/[A-Z]\d+[a-z]?/g, ""));
    const iAhead = t.search(/under way ahead/i);
    const iWay = t.search(/;\s*under way/i);
    const a = t.slice(0, iWay >= 0 ? iWay : iAhead >= 0 ? iAhead : t.length);
    const b = iWay >= 0 ? t.slice(iWay, iAhead >= 0 ? iAhead : t.length) : "";
    const c = iAhead >= 0 ? t.slice(iAhead) : "";
    const strip = (s) => s.replace(/\([^)]*\)/g, " ");
    said.startable = uniq(idsIn(strip(a))); said.underWay = uniq(idsIn(strip(b.split(".")[0]))); said.ahead = (() => {
      const sent = strip(c.replace(/^[^:]*:/, "").split(/\.\s|\.$/)[0]);
      const segs = sent.split(/\bbefore\b/);
      if (segs.length === 1) return uniq(idsIn(sent));
      const out = [...idsIn(segs[0])];
      for (let k = 1; k < segs.length - 1; k++) { const i = segs[k].lastIndexOf(","); out.push(...idsIn(i >= 0 ? segs[k].slice(i) : "")); }
      return uniq(out);
    })();
  }
  const diff = (a, b) => ({ onlyComputed: a.filter((x) => !b.includes(x)), onlyPlan: b.filter((x) => !a.includes(x)) });
  // the plan's own route lines, against the Requires columns
  const reach = (from, to) => { const seen = new Set(); const st = [to]; while (st.length) { const x = st.pop(); if (x === from) return true; if (seen.has(x) || !P.node.has(x)) continue; seen.add(x); st.push(...P.node.get(x).req); } return false; };
  const checkLine = (sp) => {
    if (!sp) return null;
    const eq = /^\*\*[^*=]*=\s*([^*]*)\*\*/.exec(sp.text);
    let body = eq ? eq[1] : sp.text.replace(/^\*\*[^*]*\*\*/, "").replace(/\*\*/g, "");
    // the route ends with its sentence: text after the last arrow stops at the first full stop
    const lastArrow = body.lastIndexOf("→");
    if (lastArrow >= 0) { const dot = body.slice(lastArrow).search(/\.(\s|$)/); if (dot >= 0) body = body.slice(0, lastArrow + dot); }
    const segs = body.split(/→|\+/).map((s) => uniq(idsIn(s.replace(/\([^)]*\)/g, ""))));
    // "A → B + C" reads as A before both B and C
    if (/\+/.test(body)) { const parts = body.split("→"); const lastSeg = parts.pop(); segs.splice(0, segs.length, ...parts.map((s) => uniq(idsIn(s.replace(/\([^)]*\)/g, "")))), uniq(idsIn(lastSeg.replace(/\([^)]*\)/g, "")))); }
    const out = [];
    for (let k = 1; k < segs.length; k++) for (const a of segs[k - 1]) for (const b of segs[k]) {
      const nb = P.node.has(b) ? [b] : P.partsOf.get(b) || [], na = P.node.has(a) ? [a] : P.partsOf.get(a) || [];
      for (const y of nb) for (const x of na) out.push({ from: x, to: y, direct: P.node.get(y).req.includes(x), through: !P.node.get(y).req.includes(x) && reach(x, y) });
    }
    return { line: sp.line, text: body.trim(), pairs: out, notInTable: out.filter((p) => !p.direct && !p.through) };
  };
  // the same plan with every lettered part merged into its task: what splitting the parts bought
  const merged = (() => {
    const base = (x) => x.replace(/^([A-Z]\d+)[a-z]$/, "$1");
    const M = { node: new Map(), partsOf: new Map() };
    for (const n of P.node.values()) {
      const b = base(n.id);
      if (!M.node.has(b)) M.node.set(b, { id: b, req: [] });
      M.node.get(b).req.push(...n.req.map(base).filter((x) => x !== b));
    }
    for (const n of M.node.values()) n.req = uniq(n.req);
    const ly = layers(M, uniq(tm.cumulative.map(base)));
    return { layers: ly.n, cycles: ly.cycles };
  })();
  const transverseCheck = (a, b) => reach(a, b);
  const commit = git(planTree || tree, ["rev-parse", "HEAD"]), branch = git(planTree || tree, ["branch", "--show-current"]);
  const blobCommit = git(planTree || tree, ["log", "-1", "--format=%h %cs", "--", cfg.plan || "GANTT.md"]);
  return {
    merged, reachesWithout: (a, b) => !transverseCheck(a, b),
    proposal: proposal ? { source: proposal.source, about: proposal.about, applied: proposal.applied, failed: proposal.failed, added: proposal.added, removed: proposal.removed, treeLayers: proposal.treeLayers } : null,
    tree: planTree || tree, leanTree: planTree ? tree : null, commit, branch, planFile: cfg.plan || "GANTT.md", planCommit: blobCommit, target,
    nodes: Ly.closure.size, layers: Ly.n, layersOut, milestones: msOut,
    critical: critical.map(task), chainsOfMaxLength: chainsAll.length, chains: chainsAll,
    nearChains: chains(P, Ly, [...Ly.closure].filter((x) => Ly.layer.get(x) === Ly.n - 1 && tm.cumulative.includes(x)), 200),
    startable: { computed: startable, plan: said.startable, ...diff(startable, said.startable), runSince: said.startable.filter(isRun) },
    ahead: { computed: ahead, plan: said.ahead, ...diff(ahead, said.ahead) },
    underWayPlan: said.underWay,
    commonRead: { members: P.commonRead, check: checkLine(plan.special.commonRead) },
    finalJoin: checkLine(plan.special.finalJoin),
    cycles: Ly.cycles, warnings: uniq([...P.warnings]), notes: uniq([...P.node.values()].flatMap((n) => n.notes)),
    conditional: [...P.node.values()].filter((n) => n.conditional.length && Ly.closure.has(n.id)).map((n) => `${n.id}: ${n.conditional.join(", ")}`),
    standingsSource: reeval.length ? `${cfg.reevaluation} (${reevalDate || "no date"})` : "none",
    all: [...Ly.closure].sort(byId).map(task),
    lanes: plan.lanes.map((l) => ({ name: l.name, count: l.count, start: uniq(idsIn(l.start)), handoffs: l.handoffs })),
    plan: P,
  };
}

// ------------------------------------------------------------------ text

const W = 118;
const wrap = (text, indent = "", hang = indent + "   ") => {
  const words = String(text).split(/\s+/); const out = []; let line = indent;
  for (const w of words) { if (line.trim() && (line + " " + w).length > W) { out.push(line); line = hang + w; } else line = line.trim() ? line + " " + w : indent + w; }
  if (line.trim()) out.push(line);
  return out;
};
const gtext = (g) => `${g.statements} tied, met ${g.met} at most, missed ${g.missed}${g.waits ? `, ${g.waits} wait for a person` : ""}`;
const sctext = (sc) => Object.entries(sc).map(([k, n]) => `${n} ${k}`).join(", ");
const list = (a) => (a.length ? a.join(" ") : "none");

export function renderPath(v) {
  if (v.missing) return [`No path: ${v.missing} not found in ${v.tree}.`];
  const L = [];
  L.push(...wrap(`PATH TO ${v.target}: ${v.planFile} in ${v.tree} at ${v.commit ? v.commit.slice(0, 8) : "no commit"}${v.branch ? ` (${v.branch})` : ""}; the file last changed ${v.planCommit || "?"}. Computed from its Requires columns; standings from ${v.standingsSource} and the plan's rows. Nothing is ranked or judged.`));
  if (v.proposal) L.push(...wrap(`A PROPOSAL, NOT THE TREE'S PLAN: ${v.proposal.removed.length} edges removed and ${v.proposal.added.length} added from ${v.proposal.source || "the overrides file"} (${v.proposal.applied.length} changes${v.proposal.failed.length ? `; ${v.proposal.failed.length} could not apply: ${v.proposal.failed.join("; ")}` : ""}). The tree's own table gives ${v.proposal.treeLayers} layers; with the proposal, ${v.layers}.`));
  L.push(...wrap(`${v.target} needs ${v.nodes} tasks and lettered parts. ${v.layers} LAYERS: the shortest route to ${v.target}'s exit is ${v.layers} sequential steps.`));
  L.push(...wrap(`Milestones: ${v.milestones.map((m) => m.shownOnly ? `${m.id} ${m.total ?? m.nodes} tasks (not drawn)` : `${m.id} at layer ${m.layer} (exit ${m.exits.join(", ")}${m.addedLayer !== m.layer ? `; its own tasks end at layer ${m.addedLayer}, ${m.addedExits.join(", ")}` : ""})`).join("; ")}.`));
  const past = v.milestones.filter((m) => !m.shownOnly && m.past.length);
  const per = v.all.filter((t) => t.perResultOf);
  if (per.length) L.push(...wrap(`Per result: ${per.map((t) => `${t.perResultOf} starts at layer ${v.all.find((x) => x.id === t.perResultOf).layer} on what exists, and ${t.id} sits at layer ${t.layer}`).join("; ")}. This is the row's own "Per result" wording, not a change to the plan.`));
  if (past.length) L.push(...wrap(`Reaching past their milestone (checks applied per result, counted where their requirement is): ${uniq(past.flatMap((m) => m.past)).join(", ")}; counting them, ${v.target} is reached at layer ${v.milestones.find((m) => m.id === v.target).layerAll}.`));
  for (const w of [...v.warnings, ...v.cycles.map((c) => `cycle: ${c}`)]) L.push(...wrap(`WARNING: ${w}`));
  L.push(...wrap(`With every lettered part merged into its task, the same Requires give ${v.merged.layers} layers${v.merged.cycles.length ? ` and ${v.merged.cycles.length} cycle(s), e.g. ${v.merged.cycles[0]}` : ""}.`));
  if (v.conditional.length) L.push(...wrap(`Conditional requirements, left out of the layers: ${v.conditional.join("; ")}.`));
  L.push("");
  L.push("LAYERS (tasks that can run at the same time; standings; what the graph ties to them)");
  for (const l of v.layersOut) L.push(...wrap(`${String(l.layer).padStart(2)}: ${l.tasks.join(" ")} | ${sctext(l.standings)} | ${gtext(l.graph)}`, "", "      "));
  L.push("");
  L.push(...wrap(`CRITICAL CHAIN (${v.critical.length} tasks; ${v.chainsOfMaxLength} chain${v.chainsOfMaxLength === 1 ? "" : "s"} of this length, ${v.nearChains.length} one step shorter):`));
  for (const t of v.critical) L.push(...wrap(`${t.layer.toString().padStart(2)} ${t.id.padEnd(5)} ${t.standing.words}${t.standing.differ ? ` [${t.standing.differ}]` : ""} | ${gtext(t.graph)} | needs ${list(t.requires)}`, "  ", "          "));
  if (v.chainsOfMaxLength > 1) L.push(...wrap(`Other chains of this length differ at: ${uniq(v.chains.slice(1).flatMap((c) => c.filter((x, i) => x !== v.chains[0][i]))).join(", ")}`, "  "));
  L.push("");
  L.push(...wrap(`STARTABLE NOW (computed: not met and not run, requirements all met or run, or none): ${list(v.startable.computed)}`));
  L.push(...wrap(`  the plan says: ${list(v.startable.plan)}${(v.startable.runSince || []).length ? `; the plan lists, run since: ${v.startable.runSince.join(", ")}` : ""}${v.startable.onlyPlan.filter((x) => !(v.startable.runSince || []).includes(x)).length ? `; the plan lists, the table does not allow: ${v.startable.onlyPlan.filter((x) => !(v.startable.runSince || []).includes(x)).join(", ")}` : ""}${v.startable.onlyComputed.length ? `; the table allows, the plan does not list: ${v.startable.onlyComputed.join(", ")}` : ""}`, "", "     "));
  L.push(...wrap(`UNDER WAY AHEAD OF A REQUIREMENT (computed from standings): ${list(v.ahead.computed)}`));
  L.push(...wrap(`  the plan says: ${list(v.ahead.plan)}${v.ahead.onlyPlan.length ? `; plan only: ${v.ahead.onlyPlan.join(", ")}` : ""}${v.ahead.onlyComputed.length ? `; computed only: ${v.ahead.onlyComputed.join(", ")}` : ""}${v.underWayPlan.length ? `; under way (plan): ${v.underWayPlan.join(", ")}` : ""}`, "", "     "));
  const ck = (name, c) => c ? `${name} (line ${c.line}): ${c.pairs.length} steps, ${c.pairs.filter((p) => p.direct).length} a direct requirement, ${c.pairs.filter((p) => p.through).length} through others${c.notInTable.length ? `, not in the table: ${c.notInTable.map((p) => `${p.from} → ${p.to}`).join(", ")}` : ""}` : `${name}: no such line`;
  L.push(...wrap(`THE PLAN'S OWN LINES against its table: ${ck("common read", v.commonRead.check)}; ${ck("final cone join", v.finalJoin)}.`));
  return L;
}
