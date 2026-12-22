// The programme's six stages, as the research lead named them: define, derive, identify, prove, predict, explain.
// For a task, a leg or a forward experiment, which stages it holds, computed from what is on record and never judged.
// A node can hold several. Each rule is printed with every view (STAGE_RULES), and each mark carries what set it.
import fs from "node:fs";
import path from "node:path";
import { leanIndex } from "./clusters.mjs";
import { leanStanding } from "./leanviews.mjs";
import { resolveTheorem, buildTask, tiedStatements, taskIndex } from "./task.mjs";

const uniq = (a) => [...new Set(a)];
export const STAGES = ["define", "derive", "identify", "prove", "predict", "explain"];
export const STAGE_RULES = {
  define: "a definition or state space is fixed: a Lean def, structure, inductive, class or abbrev it names, a record of kind definition, a leg classed definition, or a spec it cites (a file named SPEC)",
  derive: "a derivation document it cites (a .md that is not a stake, results, amendment, ruling, read or spec) or a theorem it names that is not checked (its file neither in the root import list nor built here, or with sorry)",
  identify: "a named identification: a leg proved and identified, a field of the short chain's Identifications with its test and owner, or a claim classed identification",
  prove: "a theorem it names whose file is checked: in the root import list (built by CI with the root) or built here (--lean-standing cache), with no sorry",
  predict: "a stake frozen before its read, of its own (a task's own plans, a leg's claim and its tied statements, an experiment's records): a comparison sealed before (read: met or missed; else not read), or a stake file it cites whose head says frozen",
  explain: "the philological backpass: a word of its own text is a headword of PHILOLOGY_BACKPASS.md with a verdict KEEP, GLOSS or AMEND, or a paper sentence of it in the forward store's papers re-evaluation",
};
export const MARK = { on: "✓", off: "–" };

// the backpass: headwords and their verdicts
export function parseBackpass(text) {
  if (!text) return [];
  const L = text.split("\n"), heads = [];
  L.forEach((l, i) => { const m = /^\*\*([A-Z][A-Z' ,/()-]+?)\.\*\*/.exec(l); if (m) heads.push({ i, w: m[1] }); });
  const out = [];
  heads.forEach((h, k) => {
    const body = L.slice(h.i, k + 1 < heads.length ? heads[k + 1].i : L.length).join("\n");
    const v = /\*\*(KEEP|GLOSS|AMEND)\b/.exec(body);
    if (!v) return;
    for (const w of h.w.split(/,\s*/)) out.push({ word: w.trim().toLowerCase(), verdict: v[1], line: h.i + 1 });
  });
  return out;
}

const DECL = /^\s*(?:@\[[^\]]*\]\s*)?(?:noncomputable\s+|private\s+|protected\s+)*(def|structure|inductive|class|abbrev|instance)\b/;
const NOT_DERIVATION = /STAKE|RESULT|AMEND|RULING|_READ|SPEC|PREREG|REVIEW|MISFITS|CAMPAIGNS|README|LEDGER|CLAIMS|GANTT/i;

// the context every stage computation shares: the Lean index, file standings, the backpass, the stake reader
export function stageContext({ tree, m = null, forward = null, config = {}, cacheFile = null }) {
  const cfg = { ...(config.clusters || {}), ...(config.stages || {}) };
  const lx = leanIndex(tree, cfg);
  const st = new Map();
  const standing = (file) => { if (!st.has(file)) st.set(file, leanStanding({ tree, target: path.basename(file), cacheFile: cacheFile || path.join(path.dirname(new URL(import.meta.url).pathname), "lean_builds.json") })); return st.get(file); };
  const bpFile = cfg.backpass || "PHILOLOGY_BACKPASS.md";
  const backpass = parseBackpass(fs.existsSync(path.join(tree, bpFile)) ? fs.readFileSync(path.join(tree, bpFile), "utf8") : null);
  const rf = forward ? path.join(forward, cfg.papers_reevaluation || "papers_reevaluation.json") : null;
  const reeval = rf && fs.existsSync(rf) ? JSON.parse(fs.readFileSync(rf, "utf8")) : null;
  const cmpBy = new Map();
  if (m) for (const r of m._g.rec.values()) if (r.type === "comparison" && r.statement) { if (!cmpBy.has(r.statement.record)) cmpBy.set(r.statement.record, []); cmpBy.get(r.statement.record).push(r); }
  const stakeHead = new Map();
  const frozenOf = (p) => { if (!stakeHead.has(p)) { const f = path.join(tree, p); const head = fs.existsSync(f) ? fs.readFileSync(f, "utf8").split("\n").slice(0, 15).join(" ") : null; const d = head ? /\bFROZEN\b[^0-9]{0,20}(\d{4}-\d{2}-\d{2})?/i.exec(head) : null; stakeHead.set(p, head == null ? null : d ? { frozen: d[1] || "yes" } : { frozen: null }); } return stakeHead.get(p); };
  // definitions by name (File.name -> file:line), beside the theorem index
  const defs = new Map();
  const ldir = path.join(tree, cfg.lean_dir || "lean/CIRISHolon");
  const walkL = (d) => { if (!fs.existsSync(d)) return; for (const f of fs.readdirSync(d, { withFileTypes: true })) { const p = path.join(d, f.name); if (f.isDirectory()) walkL(p); else if (f.name.endsWith(".lean")) fs.readFileSync(p, "utf8").split("\n").forEach((l, i) => { const k = /^\s*(?:@\[[^\]]*\]\s*)?(?:noncomputable\s+|private\s+|protected\s+)*(?:def|structure|inductive|class|abbrev)\s+([^\s:(\[{]+)/.exec(l); if (k) { const key = `${path.basename(p, ".lean")}.${k[1].split(".").pop()}`; if (!defs.has(key)) defs.set(key, `${path.relative(tree, p)}:${i + 1}`); } }); } };
  walkL(ldir);
  const where = (name) => { const n = String(name), s2 = n.split(".").slice(-2).join("."); return lx.where.get(n) || lx.where.get(s2) || defs.get(n) || defs.get(s2) || null; };
  return { tree, lx, defs, where, standing, backpass, bpFile, reeval, cmpBy, frozenOf, rec: m ? m._g.rec : new Map() };
}

// one node's stages. node: { theorems: [{theorem, at}], records: [record], legs: [leg], stakes: [path], text }
export function stagesOf(node, ctx) {
  const out = Object.fromEntries(STAGES.map((s) => [s, { on: false, why: [] }]));
  const add = (s, why) => { out[s].on = true; if (why && !out[s].why.includes(why)) out[s].why.push(why); };
  // theorems: a declaration that defines, or a theorem checked or not
  for (const t of node.theorems || []) {
    if (!t || !t.at) continue;
    const [f, ln] = t.at.split(":");
    const line = (() => { try { return fs.readFileSync(path.join(ctx.tree, f), "utf8").split("\n")[Number(ln) - 1] || ""; } catch { return ""; } })();
    const name = String(t.theorem || "").split(".").slice(-2).join(".");
    if (DECL.test(line)) { add("define", `${name} (${DECL.exec(line)[1]})`); continue; }
    const s = ctx.standing(f);
    const checked = s && !s.missing && (s.imported || (s.built && s.built.state === "built")) && !s.sorry;
    if (checked) add("prove", `${name} (${s.imported ? "in the root import list" : "built here"})`);
    else add("derive", `${name} (unchecked${s && s.sorry ? ", sorry" : ""})`);
  }
  for (const r of node.records || []) {
    if (r.kind === "definition") add("define", `${r.id} (definition)`);
    for (const g of r.grounds || []) {
      const p = g.ref && g.ref.place && g.ref.place.path;
      if (!p) continue;
      if (/SPEC/i.test(path.basename(p))) add("define", `${p} (spec)`);
      else if (/\.md$/.test(p) && !NOT_DERIVATION.test(path.basename(p)) && /^(conformance|papers|engine|lean)\//.test(p)) add("derive", p);
      if (/STAKE|PREREG/i.test(path.basename(p))) (node.stakes = node.stakes || []).push(p);
    }
  }
  // predict counts the node's own records only (a task's own plans), not older statements tied to it for reading
  for (const r of node.own || node.records || []) {
    for (const c of ctx.cmpBy.get(r.id) || []) if (c.sealed === "before") add("predict", `${c.id}: ${c.match === "met" || c.match === "missed" ? c.match : "not read"}`);
    if (r.type === "comparison" && r.sealed === "before") add("predict", `${r.id}: ${r.match === "met" || r.match === "missed" ? r.match : "not read"}`);
  }
  for (const l of node.legs || []) {
    if (/definition/i.test(l.class || "")) add("define", `${l.claim} (classed definition)`);
    if (l.identified) add("identify", `${l.claim} (proved and identified)`);
    if (l.identification) add("identify", `${l.identification.field}; test: ${l.identification.test}; owner: ${l.identification.owner}`);
    if (/identification/i.test(l.class || "")) add("identify", `${l.claim} (classed identification)`);
  }
  for (const p of uniq(node.stakes || [])) { const h = ctx.frozenOf(p); if (h && h.frozen) add("predict", `${p} (frozen ${h.frozen})`); }
  const text = String(node.text || "").toLowerCase();
  for (const b of ctx.backpass) if (new RegExp(`\\b${b.word.replace(/[^a-z' ]/g, "")}(s|ed|ing)?\\b`).test(text)) add("explain", `"${b.word}" ${b.verdict}`);
  if (ctx.reeval) { const xs = Array.isArray(ctx.reeval) ? ctx.reeval : ctx.reeval.rows || []; for (const x of xs) if (node.id && (x.task === node.id || x.claim === node.id)) add("explain", "papers re-evaluation"); }
  return out;
}

export const marks = (S) => STAGES.map((s) => `${s} ${S[s].on ? MARK.on : MARK.off}`).join(" · ");

// the nodes: a leg, a task (its legs, its tied records, its theorems, its plans' stakes), an experiment
export function legNode(l, ctx) {
  const r = ctx.rec.get(l.claim);
  const th = (l.theorems || []).map((name) => ({ theorem: name, at: ctx.where(name) }));
  return { id: l.claim, theorems: th, records: [r, ...(l.tied || []).map((x) => ctx.rec.get(x.id))].filter(Boolean), legs: [l], text: l.says };
}
export function taskNode({ m, t, tree, config, W, v, ctx }) {
  const q = buildTask({ m, t, tree, config, legs: W });
  const ts = tiedStatements(m, t, ctx.TI || (ctx.TI = taskIndex(m)));
  const legs = W ? W.legs.filter((l) => l.tasks.includes(t)) : [];
  const legNodes = legs.map((l) => legNode(l, ctx));
  const me = v ? v.all.find((x) => x.id === t) : null;
  return { id: t, theorems: [...q.level.proof.flatMap((x) => x.theorems), ...legNodes.flatMap((n) => n.theorems)],
    records: uniq([...ts.direct, ...ts.viaExperiment]).map((id) => m._g.rec.get(id)).filter(Boolean).concat(legNodes.flatMap((n) => n.records)),
    own: q.experiments.flatMap((e) => (ctx.TI.byExp.get(e.id) || [])),
    legs, stakes: q.experiments.map((e) => e.stake).filter(Boolean), text: me ? me.title : "" };
}
export function experimentNode(e, ctx) {
  const th = [];
  for (const r of e.recs || []) for (const g of r.grounds || []) if (g.role === "proof" && g.ref && g.ref.place && /\.lean$/.test(g.ref.place.path || "")) { const x = resolveTheorem(g.ref.place, ctx.tree, ctx.lx, r.id); if (x.at) th.push({ theorem: x.theorem, at: x.at }); }
  return { id: e.id, theorems: th, records: e.recs || [], legs: [], text: (e.recs || []).filter((r) => r.kind === "question").map((r) => r.says).join(" ") };
}

// --stage NAME: along the route, the tasks, legs and experiments at that stage, and those missing it
export function stageView({ name, v, W, m, tree, config, exps, ctx }) {
  if (!STAGES.includes(name)) return { missing: `no stage "${name}"; stages: ${STAGES.join(", ")}` };
  const tasks = v.all.map((x) => ({ id: x.id, S: stagesOf(taskNode({ m, t: x.id.replace(/·.*$/, ""), tree, config, W, v, ctx }), ctx) }));
  const legs = (W ? W.legs : []).map((l) => ({ id: l.claim, S: stagesOf(legNode(l, ctx), ctx) }));
  const ex = (exps || []).map((e) => ({ id: e.id, S: stagesOf(experimentNode(e, ctx), ctx) }));
  const split = (xs) => ({ at: xs.filter((x) => x.S[name].on).map((x) => ({ id: x.id, why: x.S[name].why })), missing: xs.filter((x) => !x.S[name].on).map((x) => x.id) });
  return { name, rule: STAGE_RULES[name], target: v.target, tasks: split(tasks), legs: split(legs), experiments: split(ex) };
}
export function renderStage(R) {
  if (R.missing) return [R.missing];
  const L = [`STAGE ${R.name.toUpperCase()} along the route to ${R.target} (rule: ${R.rule})`];
  for (const [k, x] of [["TASKS", R.tasks], ["LEGS", R.legs], ["FORWARD EXPERIMENTS", R.experiments]]) {
    L.push(`${k}: ${x.at.length} at it, ${x.missing.length} missing it`);
    for (const a of x.at) L.push(`  ${a.id}: ${a.why.slice(0, 3).join("; ")}${a.why.length > 3 ? ` (+${a.why.length - 3})` : ""}`);
    if (x.missing.length) L.push(`  missing it: ${x.missing.join(", ")}`);
  }
  return L;
}
