// The study stores as one graph: the harvested field stores and the forward store, read together.
// Edges are built by code and written whole to <forward root>/graph.jsonl on every run; never edit it.
//
//   node tools/evidence/graph.mjs [--forward DIR] [--store DIR] [--tree DIR] [--config FILE] [--no-write] [--json] QUERY
//
// QUERY is one of:
//   --task ID          everything tied to a task by level (claim, proof, evidence, experiments); a forward plan whose every use names the task brings all its records; a stake not frozen is "planned, not run"
//   --record ID        what it rests on and what rests on it (any depth), its links, the tasks it serves
//   --file PATH        every record that names the file, and whether its bytes still match
//   --digest HEX       the same, by digest
//   --theorem NAME     every record that grounds on a Lean theorem (File.name) or a place (any part of it)
//   --falls ID         everything that needs another look if ID is taken back (rests_on closure), and its tasks
//   --orphans          statements tied to no task, tasks with no statement, rests_on naming a record no store holds
//   --since REF        what was added since a commit or a date
//   --path             the plan's route to M4 from GANTT.md in --tree: layers, critical chain, milestones (the default)
//   --milestone M3     with --path, stop at an earlier milestone
//   --against-compare  the legs under the against rule of 2026-12-19 beside the rule before it (qualifies against, drafts weighed)
//   --milestones       M1 to M4 by code: tasks, run, met, startable now, blocked and by what, ledger rows, next three on the critical chain
//   --tree [LABEL=]DIR repeatable (LABEL may hold a slash): the first is the tree for Lean, the ledger and the stores; every one is read for runs (results of frozen stakes)
//   --goals [--down NODE]  Study's M-1, mission and studies (confidence), our milestones, experiments and tasks under them (strength); --down M1|study|task
//   --papers, --paper ID   the ledger by paper, by code; one paper's rows with their class and legs
//   --paper PAPER.md     each numbered result of a paper with result markers, coloured by the leg rules from its Study record
//   --stage NAME       define|derive|identify|prove|predict|explain: what is at that stage on the route, what is missing it
//   --appendix PAPER     the blueprint appendices of a paper with result markers (PAPER.md or PAPER.tex): F (formal verification), C (computations), P (preregistration), D (dependencies), as markdown, or as LaTeX longtables for a .tex paper, headed by the tree's commit
//   --owed [--paper P] every owed test (records PREFIX.test.*, owed.mjs) grouped MATH, COMPUTATION, MEASUREMENT: what it would settle, registered or not, done so far, which results rest on it; with the Lean drafts' sorry statements outside the root
//   --predictions      every frozen stake not yet read, NATURE then INSTRUMENT: what it predicts, when frozen, what a hit or a miss means; drafts under NOT FROZEN
//   --misfit ID        the registry row, the stakes that name it and what they set against it, its records, silent plans
//   --hypotheses THM   a theorem's binders and conclusion beside every record and stake that cites it
//   --lean-standing F  imported by the root, sorry or axiom, and (with --build) whether it builds here, cached by digest
//   --lean-lint F      definitions by cases whose branches are all the same
//   --picture-pair ID --out DIR       the pair an agent gets: big-ID (the route, you are here) and task-ID, with the brief
//   --picture OUT.svg --you-are-here ID  the big picture: lanes as rows, chips by layer, the task's lane opened
//   --picture-task ID --png OUT.png   one task for an agent: what it stands on, its claims, what waits, what is on record
//   --picture-lane NAME --png OUT.png one lane of the plan, titled boxes, readable at 1,500 px
//   --task ID --brief  the picture's content as text, ending with the commands to request each item
//   --plan-tree DIR    read GANTT.md from DIR, and the Lean files and pages from --tree
//   --chain2           the short chain's page (END_TO_END_SHORT_2.md) by its groups, beside the legs citing each link
//   --requires-overrides F.json   draw the path and picture with proposed Requires edges, labelled a proposal
//   --picture OUT.svg  the path as one SVG (and OUT.html): x layer, y lane, the longest chains heavy
//   --picture-claims OUT.svg   the same with the claims that need work joined to their tasks
//   --picture-legs OUT.svg     the same with every leg (claim on the route) drawn by its weight
//   --clusters [--near]  statements that are one finding (exact) or one claim under other conditions (near)
//   --cluster ID       one cluster's members; --write-links writes the link records the format allows
//   --weak [--all]     the legs (claims on the route to the target) that are not green, weakest first
//   --claim ID|LINE    a claim at the claim level; --down LEVEL (proof, evidence, experiments) or --down for all
//   --chain            the chain theorem's page, step by step, with what the records say of each (also --short)
//   --step N           one step of the chain, expanded to its records
//   --counts           nodes and edges by kind for each store
// Lists are strongest first by the order of chains.mjs. Nothing here judges a standing or ranks tasks.
import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { build } from "./chains.mjs";
import { buildShort, renderShort, renderStep } from "./short.mjs";
import { buildPath, renderPath, parsePlan, buildPlan, setIdLetters } from "./path.mjs";
import { picture, claimsFrom, writePicture } from "./picture.mjs";
import { buildLegs, renderWeak, ORDER, LEG_RULES } from "./legs.mjs";
import { buildTask, renderTask } from "./task.mjs";
import { loadPage2, compareChain, renderChain2 } from "./chain2.mjs";
import { buildBrief, renderBrief } from "./brief.mjs";
import { buildGoals, renderGoals, renderPapers, renderPaper } from "./goals.mjs";
import { readRuns, renderTaskRuns, setRunNames } from "./runs.mjs";
import { readMet } from "./met.mjs";
import { readCloseout } from "./closeout.mjs";
import { exitOf } from "./goals.mjs";
import { setLeanTrees } from "./clusters.mjs";
import { buildMilestones, renderMilestones } from "./milestones.mjs";
import { readStudy, studyRootOf } from "./study.mjs";
import { buildWhy, renderWhy } from "./why.mjs";
import { stageContext, stagesOf, taskNode, stageView, renderStage, STAGES } from "./stages.mjs";
import { predictions, renderPredictions } from "./predictions.mjs";
import { buildAppendix, renderAppendix } from "./appendix.mjs";
import { buildPaperColours, renderPaperColours } from "./paperview.mjs";
import { buildOwed, renderOwed } from "./owed.mjs";
import { taskPicture, lanePicture, renderPng, bigPicture, whereLine } from "./taskpic.mjs";
import { laneOf } from "./picture.mjs";
import { misfitView, renderMisfit, hypothesesView, renderHypotheses, leanStanding, renderStanding, proseTheorems, leanLint, renderLint } from "./leanviews.mjs";
import { buildClusters, renderClusters, renderCluster, writeLinks, findClaim, drill, renderDrill, LEVELS } from "./clusters.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const hexOf = (d) => (typeof d === "string" ? d.replace(/^sha-256:/, "") : d && d.value ? d.value : null);
const sha256 = (buf) => crypto.createHash("sha256").update(buf).digest("hex");
const git = (dir, args) => { try { return execFileSync("git", ["-C", dir, ...args], { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"], maxBuffer: 1 << 28 }).trim(); } catch { return null; } };
const uniq = (a) => [...new Set(a)];
const W = 100;
const wrap = (text, indent = "", hang = indent + "  ") => {
  const words = String(text).split(/\s+/); const out = []; let line = indent;
  for (const w of words) { if (line.trim() && (line + " " + w).length > W) { out.push(line); line = hang + w; } else line = line.trim() ? line + " " + w : indent + w; }
  if (line.trim()) out.push(line);
  return out.join("\n");
};
const cut = (s, n = 90) => { s = String(s ?? ""); return s.length > n ? s.slice(0, s.lastIndexOf(" ", n - 3) > 20 ? s.lastIndexOf(" ", n - 3) : n - 3) + " ..." : s; };

// ------------------------------------------------------------------ nodes

export const node = {
  task: (t) => `task:${t}`,
  digest: (h) => `sha-256:${h}`,
  path: (p) => `path:${p}`,
  exp: (e) => `experiment:${e}`,
  clause: (h, c) => `clause:${h ? h.slice(0, 16) : "no-stake"}#${c}`,
  place: (p) => `place:${p.repo}@${String(p.commit).slice(0, 12)}:${p.path}#${p.at}`,
};
// a Lean place "name, line N" in File.lean gives the node theorem:File.name
export function theoremOf(place) {
  if (!place || !/\.lean$/.test(place.path || "")) return null;
  const file = path.basename(place.path, ".lean");
  const at = String(place.at || "");
  // "theorem X" or a list "theorems X (line 190), Y": the first name
  const named = /\b(?:theorems?|lemmas?|defs?|abbrev|structure|instance)\s+([A-Za-z_][\w.'!?]*)/.exec(at);
  if (named) return `theorem:${file}.${named[1].split(".").pop()}`;
  const m = /^\s*([A-Za-z_][\w.'!?]*)/.exec(at.split(",")[0]);
  return m && !/^(line|lines|the|at|in|theorems?|lemmas?|section|sections|file|files|header|module)$/i.test(m[1]) ? `theorem:${file}.${m[1]}` : null;
}
// a ref of any form as a node: a record, a file digest, a Lean theorem or a place
export function refNode(ref) {
  if (!ref) return "none";
  if (ref.record) return ref.record;
  if (ref.file) return node.digest(hexOf(ref.file));
  if (ref.place) return theoremOf(ref.place) || node.place(ref.place);
  if (ref.row) return `row:${hexOf(ref.row) || JSON.stringify(ref.row)}`;
  return JSON.stringify(ref);
}
export function kindOfNode(n) {
  const i = n.indexOf(":");
  const p = i > 0 ? n.slice(0, i) : "";
  return { task: "task", "sha-256": "digest", path: "path", experiment: "experiment", clause: "clause", place: "place", theorem: "theorem", row: "row" }[p] || "record";
}

// ------------------------------------------------------------------ edges

export function buildGraph(m) {
  const g = m._g;
  const E = [];
  const add = (from, to, kind, role, source) => E.push({ from, to, kind, role: role ?? "", source });
  const named = new Map(); // digest and path, once
  const ats = new Map(); // digest -> every "at" that names it
  const nameFile = (h, at, source, commit) => {
    if (!h) return;
    if (!ats.has(h)) ats.set(h, new Set());
    ats.get(h).add(at);
    const p = /^[^/]+\/store\//.test(at) ? at : g.checkFile(h, at).path;
    const key = h + "\t" + p;
    if (named.has(key)) return;
    named.set(key, true);
    add(node.digest(h), node.path(p), "file", commit ? `named at ${String(commit).slice(0, 12)}` : "named", source);
  };
  const atCommit = (at) => { const t = String(at || "").trim().split(/\s+/); return t.length >= 3 && /^[0-9a-f]{7,40}$/.test(t[1]) ? t[1] : null; };

  // files the harvested stores list
  for (const f of g.fields) for (const x of f.files) {
    const h = hexOf(x.digest);
    if (x.at) nameFile(h, x.at, `${f.tag}/files.jsonl`, x.commit);
    else if (x.path) nameFile(h, `${f.tag}/store/${x.path}`, `${f.tag}/files.jsonl`, null);
  }

  const recs = [...g.rec.values()].filter((r) => !r._cited || true).sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  for (const r of recs) {
    if (r.type === "statement") {
      const e = g.expOf(r).id;
      if (e) add(r.id, node.exp(e), "experiment", r._field === "forward" ? "forward" : "harvested", r.id);
      for (const gr of r.grounds || []) {
        const ref = gr.ref || {};
        const kind = gr.role;
        if (ref.record) add(r.id, ref.record, kind, "record", r.id);
        else if (ref.file) { const h = hexOf(ref.file); add(r.id, node.digest(h), kind, gr.how ? cut(gr.how, 80) : "file", r.id); if (ref.at) nameFile(h, ref.at, r.id, atCommit(ref.at)); }
        else if (ref.place) {
          const th = theoremOf(ref.place);
          add(r.id, th || node.place(ref.place), kind, th ? `${ref.place.path}, ${ref.place.at}, at ${String(ref.place.commit).slice(0, 12)}` : "place", r.id);
        } else if (ref.row) add(r.id, `row:${hexOf(ref.row) || JSON.stringify(ref.row)}`, kind, "row", r.id);
      }
    } else if (r.type === "use") {
      const t = r._task;
      add(r.statement.record, t ? node.task(t) : `task:${cut(r.task, 60)}`, "use", r.role, r.id);
    } else if (r.type === "link") {
      add(refNode(r.from), refNode(r.to), "link", r.relation, r.id);
    } else if (r.type === "comparison") {
      const h = r.stake && r.stake.file ? hexOf(r.stake.file) : null;
      add(r.statement.record, node.clause(h, r.clause), "comparison", `sealed ${r.sealed}, ${r.match || r.state}`, r.id);
      if (h && r.stake.at) nameFile(h, r.stake.at, r.id, atCommit(r.stake.at));
    }
    if (r._experiment && r.type !== "statement") add(r.id, node.exp(r._experiment), "experiment", "forward", r.id);
  }
  Object.defineProperty(E, "ats", { enumerable: false, value: ats });
  E.sort((a, b) => (a.from + "\t" + a.kind + "\t" + a.to + "\t" + a.source < b.from + "\t" + b.kind + "\t" + b.to + "\t" + b.source ? -1 : 1));
  return E;
}

export function storeOf(m, source) {
  const r = m._g.rec.get(source);
  if (r) return r._field;
  return String(source).split("/")[0];
}

export function counts(m, E) {
  const by = {};
  for (const e of E) {
    const s = storeOf(m, e.source);
    by[s] ??= { edges: {}, nodes: {}, _n: new Set() };
    by[s].edges[e.kind] = (by[s].edges[e.kind] || 0) + 1;
    for (const n of [e.from, e.to]) by[s]._n.add(n);
  }
  for (const s of Object.values(by)) { for (const n of s._n) { const k = kindOfNode(n); s.nodes[k] = (s.nodes[k] || 0) + 1; } s.nodeCount = s._n.size; s.edgeCount = Object.values(s.edges).reduce((a, b) => a + b, 0); delete s._n; }
  return by;
}

export function writeGraph(file, E) {
  fs.writeFileSync(file, E.map((e) => JSON.stringify({ from: e.from, to: e.to, kind: e.kind, role: e.role, source: e.source })).join("\n") + "\n");
}

// ------------------------------------------------------------------ the index

export function index(m, E) {
  const out = new Map(), inn = new Map();
  const push = (mp, k, v) => { if (!mp.has(k)) mp.set(k, []); mp.get(k).push(v); };
  for (const e of E) { push(out, e.from, e); push(inn, e.to, e); }
  return { out, inn, E, m, ats: E.ats || new Map() };
}

// closure over rests_on: up = what ID rests on, down = what rests on ID
export function closure(ix, id, dir) {
  const seen = new Map([[id, 0]]); const q = [id]; const order = [];
  while (q.length) {
    const x = q.shift();
    const next = dir === "up" ? (ix.out.get(x) || []).filter((e) => e.kind === "rests_on").map((e) => e.to)
      : (ix.inn.get(x) || []).filter((e) => e.kind === "rests_on").map((e) => e.from);
    for (const y of next) if (!seen.has(y)) { seen.set(y, seen.get(x) + 1); q.push(y); order.push(y); }
  }
  return order.map((y) => ({ id: y, depth: seen.get(y), held: ix.m._g.rec.has(y) }));
}

const tasksOf = (ix, id) => [...new Set((ix.out.get(id) || []).filter((e) => e.kind === "use").map((e) => `${e.to.replace(/^task:/, "")} (${e.role})`))];
const statementOf = (m, id) => { const r = m._g.rec.get(id); if (!r) return null; return r.type === "statement" ? id : r.statement ? r.statement.record : r.from ? r.from.record || null : null; };

// strongest first, by the chain order; records with no chain come last, by id
function strongest(m, ids, roleOf = () => null) {
  const g = m._g;
  const withChain = [], rest = [];
  for (const id of ids) { const s = statementOf(m, id); const c = s && m.chains[s]; if (c) withChain.push({ chain: c, role: roleOf(id), id }); else rest.push({ id }); }
  g.order(withChain);
  rest.sort((a, b) => (a.id < b.id ? -1 : 1));
  return [...withChain, ...rest];
}

const desc = (m, id) => {
  const r = m._g.rec.get(id);
  if (!r) return `${id}: no store holds it`;
  const where = r._field === "forward" ? `forward ${r._experiment}` : r._cited ? "a cited copy" : r._field;
  if (r.type === "statement") return `${id} [${r.kind}, ${r.strength || "no strength"}, ${r.held}; ${where}]: ${cut(r.says)}`;
  if (r.type === "comparison") return `${id} [comparison; ${where}]: "${cut(r.clause, 60)}", sealed ${r.sealed}, ${r.match ? r.match + (r.match === "met" ? " (at most)" : "") : r.state}`;
  if (r.type === "link") return `${id} [link; ${where}]: ${refNode(r.from)} ${r.relation} ${refNode(r.to)}`;
  if (r.type === "use") return `${id} [use; ${where}]: ${r.statement.record} -> ${r._task || cut(r.task, 40)} as ${r.role}`;
  return `${id} [${r.type}]`;
};

const MAX = 6;
const list = (L, title, items, fmt, max = MAX) => {
  L.push(`${title}: ${items.length}${items.length ? "" : " (none)"}`);
  for (const x of items.slice(0, max)) L.push(wrap(fmt(x), "  ", "      "));
  if (items.length > max) L.push(`  ... and ${items.length - max} more (--json gives all)`);
};

// ------------------------------------------------------------------ queries

export function qTask(ix, t) {
  const m = ix.m, g = m._g;
  const uses = ix.inn.get(node.task(t)) || [];
  const byRole = {};
  for (const e of uses) (byRole[e.role] ??= []).push(e.from);
  const roles = Object.fromEntries(Object.entries(byRole).map(([r, ids]) => [r, strongest(m, [...new Set(ids)], () => r).map((x) => x.id)]));
  const stmts = [...new Set(uses.map((e) => e.from))];
  const cmps = strongest(m, stmts).map((x) => x.id).flatMap((s) => (ix.out.get(s) || []).filter((e) => e.kind === "comparison").map((e) => ({ statement: s, comparison: e.source, clause: e.to, role: e.role })));
  const against = strongest(m, stmts).filter((x) => x.chain && x.chain.against.length).map((x) => ({ statement: x.id, against: x.chain.against }));
  const waits = [];
  for (const d of g.disputed.byTask.get(t) || []) waits.push({ what: `a tie of ${d.statement} to ${t}`, list: d.list });
  for (const s of stmts) for (const d of (m.chains[s] || { disputed: [] }).disputed) waits.push({ what: `${s}: a ${d.record}, ${d.tie}`, list: d.list });
  const exps = {};
  for (const s of stmts) for (const e of ix.out.get(s) || []) if (e.kind === "experiment") exps[e.to.replace(/^experiment:/, "")] = (exps[e.to.replace(/^experiment:/, "")] || 0) + 1;
  for (const e of uses) { const r = g.rec.get(e.source); if (r && r._experiment) exps[r._experiment] = exps[r._experiment] || 0; }
  return { task: t, statements: stmts.length, ties: uses.length, roles, comparisons: cmps, against, waiting: waits, experiments: exps };
}
export function tTask(ix, q) {
  const m = ix.m, L = [];
  L.push(`TASK ${q.task}: ${q.ties} ties from ${q.statements} statements. A tie is where to read, not a finding.`);
  if (!q.ties) { L.push("Nothing on record is tied to it."); return L; }
  const ROLE = ["premise", "test", "limit", "lesson", "background"];
  for (const r of [...ROLE, ...Object.keys(q.roles).filter((x) => !ROLE.includes(x))]) if (q.roles[r]) list(L, `As ${r}`, q.roles[r], (id) => desc(m, id), 3);
  const met = q.comparisons.filter((c) => /met$/.test(c.role)).length, missed = q.comparisons.filter((c) => /missed$/.test(c.role)).length;
  list(L, `Comparisons (met ${met} at most, missed ${missed}, other ${q.comparisons.length - met - missed})`, q.comparisons, (c) => `${c.statement}: ${c.role.replace(/met$/, "met (at most)")}; "${cut(c.clause.replace(/^clause:[^#]*#/, ""), 60)}"`, 3);
  list(L, "Something against", q.against, (x) => `${x.statement}: ${cut(x.against[0], 130)}${x.against.length > 1 ? ` (+${x.against.length - 1} more)` : ""}`, 3);
  list(L, "Waits for a person", q.waiting, (w) => w.what, 3);
  L.push(wrap(`Experiments (statements tied from each): ${Object.entries(q.experiments).map(([e, n]) => `${e} (${n})`).join(", ") || "none"}`));
  return L;
}

export function qRecord(ix, id) {
  const m = ix.m;
  const outs = ix.out.get(id) || [], ins = ix.inn.get(id) || [];
  return {
    record: id, held: m._g.rec.has(id), says: desc(m, id),
    restsOn: closure(ix, id, "up"), restedOnBy: closure(ix, id, "down"),
    links: [...outs.filter((e) => e.kind === "link").map((e) => ({ link: e.source, words: `this ${e.role} ${e.to}` })), ...ins.filter((e) => e.kind === "link").map((e) => ({ link: e.source, words: `${e.from} ${e.role} this` }))],
    grounds: outs.filter((e) => !["link", "use", "rests_on", "experiment", "comparison"].includes(e.kind)).map((e) => ({ kind: e.kind, to: e.to })),
    otherRefs: ins.filter((e) => !["link", "rests_on"].includes(e.kind)).map((e) => ({ kind: e.kind, from: e.from, source: e.source })),
    comparisons: outs.filter((e) => e.kind === "comparison").map((e) => ({ comparison: e.source, role: e.role })),
    experiment: (outs.find((e) => e.kind === "experiment") || {}).to || null,
    tasks: tasksOf(ix, statementOf(m, id) || id),
  };
}
export function tRecord(ix, q) {
  const L = [wrap(q.says)];
  if (!q.held && !q.otherRefs.length && !q.restedOnBy.length) return L;
  if (q.experiment) L.push(`Experiment: ${q.experiment.replace(/^experiment:/, "")}`);
  list(L, "Rests on (any depth)", q.restsOn, (x) => `${"  ".repeat(x.depth - 1)}${desc(ix.m, x.id)}`);
  list(L, "Rested on by (any depth)", q.restedOnBy, (x) => `${"  ".repeat(x.depth - 1)}${desc(ix.m, x.id)}`);
  list(L, "Linked", q.links, (l) => l.words, 4);
  list(L, "Other grounds", q.grounds, (x) => `${x.kind}: ${x.to}`, 4);
  if (q.comparisons.length) list(L, "Comparisons", q.comparisons, (c) => `${c.comparison}: ${c.role.replace(/met$/, "met (at most)")}`, 3);
  if (q.otherRefs.length) list(L, "Named by", q.otherRefs, (x) => `${x.from} (${x.kind})`, 4);
  L.push(wrap(`Tasks it serves: ${q.tasks.join(", ") || "none"}`));
  return L;
}

export function qFile(ix, { file, digest }) {
  const m = ix.m, g = m._g;
  const digests = new Set();
  if (digest) digests.add(hexOf(digest.toLowerCase()));
  if (file) for (const e of ix.inn.get(node.path(file)) || []) if (e.kind === "file") digests.add(e.from.replace(/^sha-256:/, ""));
  const rows = [];
  for (const h of digests) {
    const paths = (ix.out.get(node.digest(h)) || []).filter((e) => e.kind === "file").map((e) => e.to.replace(/^path:/, ""));
    for (const p of paths.length ? paths : [null]) {
      let c = { state: "no path on record" };
      if (p) {
        const tries = [...(ix.ats.get(h) || [])].map((at) => g.checkFile(h, at)).filter((x) => x.path === p);
        c = tries.find((x) => x.state === "match") || tries.find((x) => /^match/.test(x.state)) || tries[0] || g.checkFile(h, p);
        if (c.commit && /^match at/.test(c.state)) c.state += ` (${String(c.commit).slice(0, 8)})`;
      }
      const fromStore = p && /^[^/]+\/store\//.test(p) ? g.fields.find((f) => p.startsWith(f.tag + "/")) : null;
      if (fromStore) { const e = g.exps.get(path.basename(p, ".json")); c.state = e && e._digest === h ? "match (in the store)" : "differs (in the store)"; }
      const by = (ix.inn.get(node.digest(h)) || []).filter((e) => e.kind !== "file").map((e) => ({ record: e.from, kind: e.kind, source: e.source }));
      // a harvested experiment record's statements name it by its digest; its report names the file by path
      rows.push({ digest: h, path: p, bytes: c.state, where: c.where || null, namedBy: by });
    }
  }
  const places = [];
  if (file) for (const [n, es] of ix.inn) if (n.startsWith("place:") && n.includes(":" + file + "#")) for (const e of es) places.push({ record: e.from, kind: e.kind, place: n });
  const reports = file ? [...g.exps.values()].filter((e) => e.report === file).map((e) => ({ experiment: e.id, digest: e.report_sha256, bytes: g.checkFile(e.report_sha256, file).state })) : [];
  return { file: file || null, digest: digest || null, digests: rows, places, reports };
}
export function tFile(ix, q) {
  const L = [`FILE ${q.file || ""}${q.digest ? ` digest ${q.digest}` : ""}`];
  for (const r of q.digests.slice(0, 4)) {
    L.push(wrap(`${r.digest.slice(0, 16)} at ${r.path ?? "no path"}: bytes ${r.bytes}${r.where && !/commit/.test(r.where) ? ` (in the ${r.where === "tree" ? "tree" : "forward worktree"})` : ""}`));
    const ids = strongest(ix.m, [...new Set(r.namedBy.map((x) => x.record))]);
    list(L, "  Named by", ids, (x) => `${r.namedBy.filter((y) => y.record === x.id).map((y) => y.kind).join(", ")}: ${desc(ix.m, x.id)}`, 5);
  }
  if (q.digests.length > 4) L.push(`... ${q.digests.length - 4} more digests (--json)`);
  if (q.reports.length) list(L, "Harvested as a report", q.reports, (r) => `${r.experiment}: bytes ${r.bytes}`, 3);
  if (q.places.length) list(L, "Named as a place", strongest(ix.m, [...new Set(q.places.map((p) => p.record))]), (x) => desc(ix.m, x.id), 5);
  if (!q.digests.length && !q.places.length && !q.reports.length) L.push("No record names it.");
  return L;
}

export function qTheorem(ix, name) {
  const hits = [];
  for (const [n, es] of ix.inn) {
    if (!(n.startsWith("theorem:") || n.startsWith("place:"))) continue;
    // a name (File.theorem, File or theorem) matches theorem nodes; a path or place text matches places and a theorem's place
    const asPlace = /[\/# ]/.test(name);
    const ok = n === `theorem:${name}` || (asPlace ? n.includes(name) : n.startsWith("theorem:") && (n.endsWith("." + name) || n.slice(8).startsWith(name + ".")));
    for (const e of es) if (ok || (asPlace && n.startsWith("theorem:") && e.role.includes(name))) hits.push({ node: n, record: e.from, kind: e.kind, at: e.role });
  }
  return { theorem: name, nodes: [...new Set(hits.map((h) => h.node))], records: hits };
}
export function tTheorem(ix, q) {
  const L = [`THEOREM OR PLACE ${q.theorem}: ${q.nodes.length} node(s), ${q.records.length} ground(s)`];
  for (const n of q.nodes.slice(0, 5)) {
    const hs = q.records.filter((h) => h.node === n);
    list(L, n, strongest(ix.m, [...new Set(hs.map((h) => h.record))]), (x) => `${hs.filter((h) => h.record === x.id).map((h) => h.kind).join(", ")}: ${desc(ix.m, x.id)}`, 5);
  }
  if (!q.nodes.length) L.push("No record grounds on it.");
  return L;
}

export function qFalls(ix, id) {
  const m = ix.m;
  const down = closure(ix, id, "down");
  const ids = down.map((x) => x.id);
  const attached = [];
  for (const s of ids) for (const e of [...(ix.inn.get(s) || []), ...(ix.out.get(s) || [])]) if (["comparison", "use", "link"].includes(e.kind) && e.source !== s) attached.push({ record: e.source, kind: e.kind, on: s });
  const tasks = {};
  for (const s of [id, ...ids]) for (const t of tasksOf(ix, s)) (tasks[t.replace(/ \(.*$/, "")] ??= new Set()).add(s);
  return { record: id, held: m._g.rec.has(id), needsAnotherLook: down, attached, tasks: Object.fromEntries(Object.entries(tasks).map(([t, s]) => [t, [...s]])) };
}
export function tFalls(ix, q) {
  const L = [wrap(`IF ${q.record} IS TAKEN BACK: ${q.needsAnotherLook.length} record(s) rest on it, at any depth, and need another look. Nothing here says they fall; they rest on it.`)];
  const order = strongest(ix.m, q.needsAnotherLook.map((x) => x.id));
  const depth = Object.fromEntries(q.needsAnotherLook.map((x) => [x.id, x.depth]));
  list(L, "Rest on it", order, (x) => `depth ${depth[x.id]}: ${desc(ix.m, x.id)}`, 12);
  const k = {}; for (const a of q.attached) k[a.kind] = (k[a.kind] || 0) + 1;
  L.push(`Records about them: ${Object.entries(k).map(([a, n]) => `${n} ${a}`).join(", ") || "none"}`);
  L.push(wrap(`Tasks they serve (records of these tied to each): ${Object.entries(q.tasks).map(([t, s]) => `${t} (${s.length})`).join(", ") || "none"}`));
  return L;
}

export function qOrphans(ix, taskList) {
  const m = ix.m, g = m._g;
  const statements = [...g.rec.values()].filter((r) => r.type === "statement" && !r._cited);
  const noTask = statements.filter((s) => !(ix.out.get(s.id) || []).some((e) => e.kind === "use")).map((s) => s.id);
  const used = new Set([...ix.inn.keys()].filter((n) => n.startsWith("task:")).map((n) => n.slice(5)));
  const noStatement = taskList.filter((t) => !used.has(t));
  const restsMissing = [];
  for (const e of ix.E) if (e.kind === "rests_on" && !g.rec.has(e.to)) restsMissing.push({ record: e.from, names: e.to, store: storeOf(m, e.source) });
  const byStore = {}; for (const s of noTask) { const f = g.rec.get(s)._field; byStore[f] = (byStore[f] || 0) + 1; }
  return { statementsWithNoTask: noTask, byStore, tasksWithNoStatement: noStatement, tasksKnown: taskList.length, restsOnMissing: restsMissing };
}
export function tOrphans(ix, q) {
  const L = [];
  list(L, `Statements tied to no task (${Object.entries(q.byStore).map(([s, n]) => `${s} ${n}`).join(", ")})`, strongest(ix.m, q.statementsWithNoTask), (x) => desc(ix.m, x.id), 5);
  L.push(wrap(`Tasks with no statement: ${q.tasksWithNoStatement.length} of ${q.tasksKnown}: ${q.tasksWithNoStatement.join(", ")}`));
  list(L, "Records whose rests_on names a record no store holds", q.restsOnMissing, (x) => `${x.record} (${x.store}) rests on ${x.names}`, 8);
  return L;
}

// what was added since a commit or a date, store by store, from git
export function qSince(ix, ref, dirs) {
  const m = ix.m, g = m._g;
  const added = [], notes = [];
  for (const { tag, dir } of dirs) {
    const top = git(dir, ["rev-parse", "--show-toplevel"]);
    if (!top) { notes.push(`${tag}: not in a git repository`); continue; }
    const real = (p) => { try { return fs.realpathSync(p); } catch { return p; } };
    const rel = path.relative(real(top), real(dir)) || "."; // a temp folder behind a symlink (/var -> /private/var) is the same folder
    let names;
    if (git(top, ["rev-parse", "--verify", "--quiet", ref + "^{commit}"])) names = git(top, ["diff", "--name-only", "--diff-filter=A", ref, "--", rel]);
    else if (/^\d{4}-\d\d-\d\d/.test(ref)) names = git(top, ["log", `--since=${/^\d{4}-\d\d-\d\d$/.test(ref) ? ref + " 00:00:00" : ref}`, "--diff-filter=A", "--name-only", "--format=", "--", rel]);
    else { notes.push(`${tag}: ${ref} is not a commit there`); continue; }
    const untracked = git(top, ["ls-files", "--others", "--exclude-standard", "--", rel]) || "";
    for (const f of new Set([...(names || "").split("\n"), ...untracked.split("\n")])) {
      if (!/\/records\/[^/]+\.json$/.test(f)) continue;
      const id = path.basename(f, ".json");
      if (g.rec.has(id) && !g.rec.get(id)._cited && !added.some((a) => a.record === id)) added.push({ record: id, store: tag, file: f, committed: !untracked.split("\n").includes(f) });
    }
  }
  const ids = new Set(added.map((a) => a.record));
  const edges = ix.E.filter((e) => ids.has(e.source));
  const k = {}; for (const e of edges) k[e.kind] = (k[e.kind] || 0) + 1;
  return { since: ref, records: added, edgesByKind: k, edges: edges.length, notes };
}
export function tSince(ix, q) {
  const L = [`SINCE ${q.since}: ${q.records.length} record(s) added, ${q.edges} edge(s) (${Object.entries(q.edgesByKind).map(([a, n]) => `${n} ${a}`).join(", ") || "none"})`];
  const t = {}; for (const a of q.records) { const r = ix.m._g.rec.get(a.record); const k = `${a.store} ${r.type}`; t[k] = (t[k] || 0) + 1; }
  L.push(wrap(`By store and type: ${Object.entries(t).map(([a, n]) => `${n} ${a}`).join(", ") || "none"}`));
  list(L, "Statements added", strongest(ix.m, q.records.map((a) => a.record).filter((id) => ix.m._g.rec.get(id).type === "statement")), (x) => desc(ix.m, x.id), 8);
  for (const n of q.notes) L.push(n);
  return L;
}

// ------------------------------------------------------------------ command line

export function load({ store, forward, tree, config, forwardMore = [] }) {
  const m = build({ store, tree, config, forward, forwardMore });
  const E = buildGraph(m);
  return { m, E, ix: index(m, E) };
}

export function taskListOf(m, config, forward) {
  const ts = new Set(Object.keys((m._g.qfile && m._g.qfile.questions) || {}));
  for (const tl of config.task_lists || []) {
    const p = path.resolve(forward || ".", tl.path);
    if (!fs.existsSync(p)) continue;
    const j = JSON.parse(fs.readFileSync(p, "utf8"));
    for (const x of Array.isArray(j) ? j : Object.values(j)) if (x && x[tl.field]) ts.add(x[tl.field]);
  }
  return [...ts].sort();
}

function main(argv) {
  const o = { json: false, write: true, config: path.join(HERE, "config.json"), q: "path", arg: null, milestone: null };
  const Q = { "--task": "task", "--record": "record", "--file": "file", "--digest": "digest", "--theorem": "theorem", "--falls": "falls", "--since": "since" };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--json") o.json = true;
    else if (a === "--no-write") o.write = false;
    else if (a === "--orphans") o.q = "orphans";
    else if (a === "--counts") o.q = "counts";
    else if (a === "--short" || a === "--chain") o.q = "short";
    else if (a === "--path") o.q = "path";
    else if (a === "--milestone") o.milestone = argv[++i];
    else if (a === "--requires-overrides") o.overrides = argv[++i];
    else if (a === "--plan-tree") o.planTree = path.resolve(argv[++i]);
    else if (a === "--brief") o.brief = true;
    else if (a === "--misfit") { o.q = "misfit"; o.arg = argv[++i]; }
    else if (a === "--hypotheses") { o.q = "hypotheses"; o.arg = argv[++i]; }
    else if (a === "--lean-standing") { o.q = "lean-standing"; o.arg = argv[++i]; }
    else if (a === "--lean-lint") { o.q = "lean-lint"; o.arg = argv[++i]; }
    else if (a === "--build") o.build = true;
    else if (a === "--you-are-here") o.here = argv[++i];
    else if (a === "--picture-pair") { o.q = "picture-pair"; o.arg = argv[++i]; }
    else if (a === "--out") o.out = path.resolve(argv[++i]);
    else if (a === "--png") o.png = path.resolve(argv[++i]);
    else if (a === "--picture-task") { o.q = "picture-task"; o.arg = argv[++i]; }
    else if (a === "--picture-lane") { o.q = "picture-lane"; o.arg = argv[++i]; }
    else if (a === "--chain2") o.q = "chain2";
    else if (a === "--picture") { o.q = "picture"; o.arg = argv[++i]; }
    else if (a === "--picture-claims") { o.q = "picture"; o.arg = argv[++i]; o.claims = true; }
    else if (a === "--picture-legs") { o.q = "picture"; o.arg = argv[++i]; o.legs = true; }
    else if (a === "--clusters") o.q = "clusters";
    else if (a === "--weak") o.q = "weak";
    else if (a === "--all") o.all = true;
    else if (a === "--near") o.near = true;
    else if (a === "--write-links") o.writeLinks = true;
    else if (a === "--cluster") { o.q = "cluster"; o.arg = argv[++i]; }
    else if (a === "--claim") { o.q = "claim"; o.arg = argv[++i]; }
    else if (a === "--down") { if (argv[i + 1] && LEVELS.includes(argv[i + 1])) o.level = argv[++i]; else if (argv[i + 1] && !argv[i + 1].startsWith("--")) o.downNode = argv[++i]; else o.level = "experiments"; }
    else if (a === "--goals") o.q = "goals";
    else if (a === "--milestones") o.q = "milestones";
    else if (a === "--qualifies-proposal" || a === "--against-compare") { o.q = "weak"; o.qualifiesProposal = true; }
    else if (a === "--tree") { const x = argv[++i]; const k = x.indexOf("="); (o.trees = o.trees || []).push(k > 0 && fs.existsSync(x.slice(k + 1)) ? { label: x.slice(0, k), dir: path.resolve(x.slice(k + 1)) } : { label: null, dir: path.resolve(x) }); }
    else if (a === "--papers") o.q = "papers";
    else if (a === "--stage") { o.q = "stage"; o.arg = argv[++i]; }
    else if (a === "--predictions") o.q = "predictions";
    else if (a === "--owed") o.owed = true;
    else if (a === "--appendix") { o.q = "appendix"; o.arg = path.resolve(argv[++i]); }
    else if (a === "--as-command") o.command = argv[++i];
    else if (a === "--paper") { const x = argv[++i]; if (/\.(md|tex)$/i.test(x) && fs.existsSync(x)) { o.q = "paper-colours"; o.arg = path.resolve(x); } else { o.q = "paper"; o.arg = x; } }
    else if (LEVELS.includes(a.slice(2)) && a.startsWith("--")) o.level = a.slice(2);
    else if (a === "--step") { o.q = "step"; o.arg = argv[++i]; }
    else if (Q[a]) { o.q = Q[a]; o.arg = argv[++i]; }
    else if (["--forward", "--store", "--config"].includes(a)) o[a.slice(2)] = argv[++i];
    else if (a === "-h" || a === "--help") { process.stdout.write(fs.readFileSync(fileURLToPath(import.meta.url), "utf8").split("\n").slice(0, 25).map((l) => l.replace(/^\/\/ ?/, "")).join("\n") + "\n"); return 0; }
    else { process.stderr.write(`unknown argument: ${a}\n`); return 2; }
  }
  if (o.owed) { if (o.q === "paper-colours") o.owedPaper = o.arg; else if (o.q === "paper") { process.stderr.write(`--owed --paper needs a paper file: ${o.arg}\n`); return 2; } o.q = "owed"; }
  const config = JSON.parse(fs.readFileSync(o.config, "utf8"));
  setRunNames(config.runs);
  const root = git(process.cwd(), ["rev-parse", "--show-toplevel"]) || process.cwd();
  const common = git(process.cwd(), ["rev-parse", "--path-format=absolute", "--git-common-dir"]);
  const firstOf = (...ps) => ps.find((p) => p && fs.existsSync(p)) || ps[0];
  const store = path.resolve(o.store || process.env.STUDY_STORE || firstOf(path.resolve(root, config.store_default), common && path.resolve(path.dirname(common), config.store_default)));
  const trees = (o.trees && o.trees.length ? o.trees : [{ label: null, dir: path.resolve(root) }]).map((t) => ({ ...t, label: t.label || git(t.dir, ["branch", "--show-current"]) || path.basename(t.dir), commit: git(t.dir, ["rev-parse", "--short", "HEAD"]) }));
  const tree = trees[0].dir;
  const ownFwd = o.trees && o.trees.length ? path.join(tree, config.forward_in_tree || "study/forward") : null;
  const forward = o.forward ? path.resolve(o.forward) : ownFwd && fs.existsSync(ownFwd) ? ownFwd : config.forward_default ? path.resolve(root, config.forward_default) : null;
  let runsMemo = null;
  // the plan row of a task (its deliverable, from GANTT.md in the plan tree), for MET's clauses
  const rowOf = (() => { let P = null; return (id) => { if (!P) { const f = path.join(o.planTree || tree, (config.path || {}).plan || "GANTT.md"); setIdLetters((config.path || {}).id_letters); P = fs.existsSync(f) ? buildPlan(parsePlan(fs.readFileSync(f, "utf8"), config.path || {}), config.path || {}) : { node: new Map() }; } const n = P.node.get(id); return n && n.title ? n.title : null; }; })();
  const metData = readMet(path.join(HERE, (config.met || {}).file || "met.json"));
  const runsOf = () => { if (!runsMemo) { runsMemo = readRuns(trees, { met: metData, rowOf }); runsMemo.closeouts = (config.closeouts || []).map((c) => readCloseout(trees, c)); } return runsMemo; };
  // --appendix reads the trees; the evidence graph adds its dependencies when a store is there
  const appendixOut = (ixA) => { const X = buildAppendix({ tree, paper: o.arg, cfg: config.appendix || {}, ix: ixA }); if (X.missing) { process.stderr.write(`${X.missing}\n`); return 2; } process.stdout.write(o.json ? JSON.stringify({ ...X, results: X.results.map(({ decls, ...r }) => ({ ...r, decls: decls.map(({ _d, ...d }) => d) })), F: X.F.map((f) => ({ ref: f.result.ref, status: f.status })), C: X.C.map(({ result, ...c }) => ({ ref: result.ref, ...c })), D: X.D.map((d) => ({ ref: d.result.ref, uses: d.uses })) }, null, 1) + "\n" : renderAppendix(X, { command: o.command || null }).join("\n") + "\n"); return 0; };
  if (o.q === "appendix" && !fs.existsSync(path.join(store, "store", "records"))) return appendixOut(null);
  if (!fs.existsSync(path.join(store, "store", "records"))) { process.stderr.write(`no store at ${store} (give --store)\n`); return 2; }
  if (forward && !fs.existsSync(forward)) { process.stderr.write(`no forward store at ${forward} (give --forward)\n`); return 2; }
  // with several trees, each tree's forward store is read too (chains.mjs loadForwards), and its Lean files
  const forwardMore = trees.slice(1).map((t) => path.join(t.dir, config.forward_in_tree || "study/forward")).filter((d) => fs.existsSync(d) && path.resolve(d) !== forward);
  setLeanTrees(tree, trees.slice(1).map((t) => t.dir));
  const { m, E, ix } = load({ store, forward, tree, config, forwardMore });
  if (o.write && forward) writeGraph(path.join(forward, config.graph_file || "graph.jsonl"), E);
  let q, t;
  // a task's runs (runs.mjs), put after the view's first line (or the line matching at)
  const withRuns = (L, id, vv, at = null) => {
    const R = runsOf(); if (!R.byTask.has(id)) return L;
    const block = [`RUNS OF FROZEN STAKES FOR ${id} (trees ${R.trees.map((x) => x.label).join(" + ")}; ${R.isRun(id) ? `standing: ${R.words(id)}` : "none run"}):`, ...renderTaskRuns(id, R, { exit: vv && !vv.missing ? exitOf(vv, id) : null, indent: "  " })];
    const k = at ? Math.max(0, L.findIndex((l) => at.test(l))) : 0;
    return [...L.slice(0, k + 1), ...block, ...L.slice(k + 1)];
  };
  const pathOf = () => buildPath({ tree, ix, config, forward, runs: runsOf(), milestone: o.milestone, overrides: o.overrides ? JSON.parse(fs.readFileSync(o.overrides, "utf8")) : null, planTree: o.planTree });
  const drawnLine = (v) => `Drawn from ${v.planFile} at ${v.commit ? v.commit.slice(0, 8) : "?"} in ${v.tree}; Lean from ${tree}; forward store ${forward || "none"}${forwardMore.length ? ` + ${forwardMore.join(" + ")}` : ""}; ${new Date().toISOString().slice(0, 10)}.`;
  const pngOut = (svgFile, pic) => { fs.writeFileSync(svgFile, pic.svg); const r = o.png ? renderPng(svgFile, o.png, pic.width, pic.height, (config.picture || {}).chrome) : { png: null }; return r; };
  const studyOf = () => readStudy(studyRootOf(store), (config.goals || {}).study_mission || "holon", { treeForHarvest: tree });
  const stagesFor = (v, W, ids) => { const ctx = stageContext({ tree, m, forward, config }); return new Map(ids.map((id) => [id, stagesOf(taskNode({ m, t: id.replace(/·.*$/, ""), tree, config, W, v, ctx }), ctx)])); };
  const legsByTaskOf = (W) => { const M = new Map(); for (const l of W.legs) for (const tk of l.tasks) { if (!M.has(tk)) M.set(tk, []); M.get(tk).push(l); } return M; };
  if (o.q === "misfit") { let v = null; try { v = pathOf(); if (v.missing) v = null; } catch { v = null; } q = misfitView({ m, tree, id: o.arg, cfg: { ...(config.task || {}), ...(config.clusters || {}) }, v }); t = (_ix, x) => renderMisfit(x); }
  else if (o.q === "hypotheses") { q = hypothesesView({ m, tree, name: o.arg, cfg: config.clusters || {} }); t = (_ix, x) => renderHypotheses(x); }
  else if (o.q === "lean-standing") { q = leanStanding({ tree, target: o.arg, build: !!o.build, cacheFile: path.join(HERE, (config.lean || {}).build_cache || "lean_builds.json"), cfg: config.lean || {} }); t = (_ix, x) => renderStanding(x); }
  else if (o.q === "lean-lint") { q = leanLint(tree, o.arg); t = (_ix, x) => renderLint(x); }
  else if (o.q === "picture-pair" || (o.q === "picture" && o.here)) {
    const v = pathOf();
    if (v.missing) { process.stderr.write(`no path: ${v.missing}\n`); return 2; }
    const id = o.q === "picture-pair" ? o.arg : o.here;
    if (!v.all.some((x) => x.id === id)) { process.stderr.write(`${id} is not on the route to ${v.target}\n`); return 2; }
    const W = buildLegs({ C: buildClusters(m, config.clusters || {}), m, v, tree, forward, config });
    const lanes = laneOf(v);
    const G = buildGoals({ tree, forward, v, W, config, legsByTask: legsByTaskOf(W), m, S: studyOf() });
    const why = buildWhy({ S: G.S, G, v, t: id, m, exps: G._exps, tree, config, stages: stagesFor(v, W, [id]).get(id) });
    const big = bigPicture(v, lanes, legsByTaskOf(W), id, { drawn: drawnLine(v), goals: G, why });
    const chrome = (config.picture || {}).chrome;
    if (o.q === "picture") {
      const svgFile = path.resolve(o.arg); fs.writeFileSync(svgFile, big.svg);
      const r = o.png ? renderPng(svgFile, o.png, big.width, big.height, chrome) : { png: null };
      q = { svg: svgFile, png: r.png, width: big.width, height: big.height }; t = (_ix, x) => [`Wrote ${x.svg}${x.png ? ` and ${x.png}` : ""} (${x.width} x ${x.height}).`];
    } else {
      const dir = o.out || process.cwd(); fs.mkdirSync(dir, { recursive: true });
      const B = buildBrief({ m, v, W, t: id, tree, config }); B.where = whereLine(v, lanes, id); B.why = why;
      const task = taskPicture(B, { drawn: drawnLine(v) });
      const files = {};
      for (const [name, pic] of [[`big-${id}`, big], [`task-${id}`, task]]) { const sv = path.join(dir, `${name}.svg`); fs.writeFileSync(sv, pic.svg); const r = renderPng(sv, path.join(dir, `${name}.png`), pic.width, pic.height, chrome); files[name] = { svg: sv, png: r.png, size: `${pic.width} x ${pic.height}`, why: r.why || null }; }
      const bf = path.join(dir, `task-${id}.brief.txt`); fs.writeFileSync(bf, renderBrief(B, { forward }).join("\n") + "\n"); files.brief = bf;
      q = files; t = (_ix, x) => [`Wrote, for ${id}:`, ...Object.entries(x).map(([k, f]) => typeof f === "string" ? `  ${f}` : `  ${f.png || f.svg} (${f.size})${f.why ? `; no PNG: ${f.why}` : ""}`)];
    }
  }
  else if ((o.q === "task" && o.brief) || o.q === "picture-task") {
    const v = pathOf();
    if (v.missing) { process.stderr.write(`no path: ${v.missing}\n`); return 2; }
    const W = buildLegs({ C: buildClusters(m, config.clusters || {}), m, v, tree, forward, config });
    const B = buildBrief({ m, v, W, t: o.arg, tree, config });
    if (B.missing) { process.stderr.write(`${B.missing}\n`); return 2; }
    B.where = whereLine(v, laneOf(v), o.arg);
    { const G = buildGoals({ tree, forward, v, W, config, legsByTask: legsByTaskOf(W), m, S: studyOf() }); B.why = buildWhy({ S: G.S, G, v, t: o.arg, m, exps: G._exps, tree, config, stages: stagesFor(v, W, [o.arg]).get(o.arg) }); }
    if (o.q === "picture-task") {
      const pic = taskPicture(B, { drawn: drawnLine(v) });
      const svgFile = o.png ? o.png.replace(/\.png$/i, "") + ".svg" : path.resolve(`${o.arg}.svg`);
      const r = pngOut(svgFile, pic);
      q = { svg: svgFile, png: r.png, why: r.why || null, width: pic.width, height: pic.height }; t = (_ix, x) => [`Wrote ${x.svg}${x.png ? ` and ${x.png}` : ""} (${x.width} x ${x.height})${x.why ? `; no PNG: ${x.why}` : ""}.`];
    } else { q = B; let vv = null; try { vv = pathOf(); } catch { vv = null; } t = () => withRuns(renderBrief(B, { forward }), o.arg, vv, /^BRIEF FOR /); }
  }
  else if (o.q === "picture-lane") {
    const v = pathOf();
    if (v.missing) { process.stderr.write(`no path: ${v.missing}\n`); return 2; }
    const pic = lanePicture(v, o.arg, laneOf(v), { drawn: drawnLine(v) });
    if (pic.missing) { process.stderr.write(`${pic.missing}\n`); return 2; }
    const svgFile = o.png ? o.png.replace(/\.png$/i, "") + ".svg" : path.resolve(`lane.svg`);
    const r = pngOut(svgFile, pic);
    q = { svg: svgFile, png: r.png, width: pic.width, height: pic.height }; t = (_ix, x) => [`Wrote ${x.svg}${x.png ? ` and ${x.png}` : ""} (${x.width} x ${x.height}).`];
  }
  else if (o.q === "stage") {
    const v = pathOf();
    if (v.missing) { process.stderr.write(`no path: ${v.missing}\n`); return 2; }
    const W = buildLegs({ C: buildClusters(m, config.clusters || {}), m, v, tree, forward, config });
    const G = buildGoals({ tree, forward, v, W, config, legsByTask: legsByTaskOf(W), m, S: studyOf() });
    q = stageView({ name: o.arg, v, W, m, tree, config, exps: G._exps, ctx: stageContext({ tree, m, forward, config }) }); t = (_ix, x) => renderStage(x);
  }
  else if (o.q === "appendix") return appendixOut(ix);
  else if (o.q === "paper-colours") { q = buildPaperColours({ C: buildClusters(m, config.clusters || {}), m, tree, forward, config, paper: o.arg }); t = (_ix, x) => renderPaperColours(x); if (o.json) q = { ...q, rows: q.rows.map(({ has, ...r }) => r) }; }
  else if (o.q === "owed") { q = buildOwed({ recs: m._g.rec, prefix: (config.paper_statements || {}).prefix || "paper.clean", paper: o.owedPaper || null, tree, acfg: config.appendix || {} }); t = (_ix, x) => renderOwed(x); }
  else if (o.q === "predictions") { q = predictions({ tree, m, natureWords: (config.predictions || {}).nature_words || undefined }); t = (_ix, x) => renderPredictions(x); }
  else if (o.q === "task") {
    let legs = null;
    try { const v = pathOf(); if (!v.missing) legs = buildLegs({ C: buildClusters(m, config.clusters || {}), m, v, tree, forward, config }); } catch { legs = null; }
    q = { ...buildTask({ m, t: o.arg, tree, config, legs }), ties: qTask(ix, o.arg) };
    let vv = null; try { vv = pathOf(); } catch { vv = null; }
    t = (_ix, x) => withRuns(renderTask(x), o.arg, vv);
  }
  else if (o.q === "record") { q = qRecord(ix, o.arg); t = tRecord; }
  else if (o.q === "file") { q = qFile(ix, { file: o.arg }); t = tFile; }
  else if (o.q === "digest") { q = qFile(ix, { digest: o.arg }); t = tFile; }
  else if (o.q === "theorem") {
    q = qTheorem(ix, o.arg);
    const P = proseTheorems(m, tree, config.clusters || {});
    const keys = [...P.idx.keys()].filter((k) => k === o.arg || k.endsWith(`.${o.arg}`));
    q.prose = keys.map((k) => ({ theorem: k, at: P.where.get(k), records: P.idx.get(k) }));
    t = (_ix, x) => [...tTheorem(ix, x), ...(x.prose.length ? x.prose.flatMap((p) => [`NAMED IN WORDS: ${p.theorem} at ${p.at}, by ${p.records.length} statement(s)`, ...p.records.slice(0, 6).map((r) => `  ${r}`)]) : ["Named in no statement's words."])];
  }
  else if (o.q === "falls") { q = qFalls(ix, o.arg); t = tFalls; }
  else if (o.q === "milestones") {
    const v = pathOf();
    if (v.missing) { process.stderr.write(`no path: ${v.missing}\n`); return 2; }
    const G = buildGoals({ tree, forward, v, W: null, config, legsByTask: null, m, S: null, runs: runsOf() });
    q = buildMilestones({ G, v });
    t = () => renderMilestones(q, { G, v, trees, planLine: `Plan ${v.planFile} in ${v.tree} at ${v.commit ? v.commit.slice(0, 8) : "?"}; standings from ${v.standingsSource}, a run's from its results; forward store ${forward || "none"}${forwardMore.length ? ` + ${forwardMore.join(" + ")}` : ""}.` });
  }
  else if (["goals", "papers", "paper"].includes(o.q) || (o.q === "path" && !o.json && !o.noGoals)) {
    const v = pathOf();
    if (v.missing) { process.stderr.write(`no path: ${v.missing}\n`); return 2; }
    let W = null; try { W = buildLegs({ C: buildClusters(m, config.clusters || {}), m, v, tree, forward, config }); } catch { W = null; }
    const G = buildGoals({ tree, forward, v, W, config, legsByTask: W ? legsByTaskOf(W) : null, m, S: studyOf(), runs: runsOf() });
    const standing = (id) => { const x = v.all.find((y) => y.id === id); return x ? x.standing.words : "?"; };
    const stagesByTask = o.q === "goals" && W ? stagesFor(v, W, v.all.map((x) => x.id)) : null;
    if (o.q === "goals") { q = G; t = () => renderGoals(G, { down: o.downNode || null, standing, legsByTask: W ? legsByTaskOf(W) : null, stagesByTask }); if (o.json) q = { ...G, papers: G.papers.map(({ rows_, ...p }) => p) }; }
    else if (o.q === "papers") { q = G.papers.map(({ rows_, ...p }) => p); t = () => renderPapers(G); }
    else if (o.q === "paper") {
      const lbt = new Map(); if (W) for (const l of W.legs) for (const th of l.theorems || []) { const k = th.split(".").pop(); if (!lbt.has(k)) lbt.set(k, []); lbt.get(k).push(`${l.claim.replace(/^steelman\./, "")} ${l.colour}`); }
      const rf = forward ? path.join(forward, "papers_reevaluation.json") : null;
      const readers = rf && fs.existsSync(rf) ? JSON.parse(fs.readFileSync(rf, "utf8")) : null;
      q = G.papers.find((x) => x.paper === o.arg) || null; t = () => renderPaper(G, o.arg, lbt, readers ? (Array.isArray(readers) ? readers : readers.rows || []) : null);
    }
    else { q = v; t = () => [...renderGoals(G, { standing, legsByTask: W ? legsByTaskOf(W) : null }), "", ...renderPath(v)]; }
  }
  else if (o.q === "path") { q = buildPath({ tree, ix, config, forward, runs: runsOf(), milestone: o.milestone, overrides: o.overrides ? JSON.parse(fs.readFileSync(o.overrides, "utf8")) : null, planTree: o.planTree }); t = (_ix, v) => renderPath(v); if (o.json) { const { plan, ...rest } = q; q = rest; } }
  else if (o.q === "picture") {
    const v = buildPath({ tree, ix, config, forward, runs: runsOf(), milestone: o.milestone, overrides: o.overrides ? JSON.parse(fs.readFileSync(o.overrides, "utf8")) : null, planTree: o.planTree });
    if (v.missing) { process.stderr.write(`no path: ${v.missing}\n`); return 2; }
    let claims = o.claims ? claimsFrom(forward, config.picture || {}) : null;
    if (o.legs) { const W = buildLegs({ C: buildClusters(m, config.clusters || {}), m, v, tree, forward, config }); claims = { legs: true, rules: W.rules, source: "the legs (legs.mjs)", items: W.legs.map((l) => ({ line: l.line, claim: `${l.claim}: ${l.says} [${l.why}]${l.identification ? ` [identified as ${l.identification.field}; test: ${l.identification.test}; owner: ${l.identification.owner}]` : ""}`, class: l.class, verdict: l.colour, identified: l.identified, tasks: l.tasks, width: l.width })), counts: W.counts, provedIdentified: W.provedIdentified }; }
    const label = `${v.planFile} at ${v.commit ? v.commit.slice(0, 8) : "no commit"}${v.branch ? ` (${v.branch})` : ""}`;
    const pic = picture(v, { claims, title: `The plan to ${v.target}: ${v.layers} layers, ${v.all.length} tasks and parts (${label})${v.proposal ? ", WITH A PROPOSAL" : ""}`,
      subtitle: `x: dependency layer, computed from the Requires columns; y: lane, from the lanes table. Heavy: the longest chains. Hover a node for its row.`,
      foot: `Drawn by tools/evidence/graph.mjs from ${v.tree}${v.leanTree ? ` (plan) and ${v.leanTree} (Lean files and pages)` : ""}${claims ? `; ${claims.legs ? `legs: ${claims.items.length} claims on the route, weighed by legs.mjs (${Object.entries(claims.counts).map(([k, n]) => `${n} ${k}`).join(", ")}; ${claims.provedIdentified} of the thick green proved and identified)` : `claims that need work from ${claims.source} (${claims.items.length}, load-bearing or unmarked)`}` : ""}. Standings: ${v.standingsSource}.` });
    const html = writePicture(path.resolve(o.arg), pic.svg, `The plan to ${v.target}`);
    const pr = o.png ? renderPng(path.resolve(o.arg), o.png, pic.width, pic.height, (config.picture || {}).chrome) : null;
    q = { svg: path.resolve(o.arg), html, png: pr ? pr.png : null, readableAt1500: false, note: "too many boxes to read at 1,500 px; use --picture-lane NAME for each lane", height: pic.height, width: pic.width, layers: v.layers, nodes: v.all.length, claims: claims ? claims.items.length : null, lanes: pic.lanes };
    t = (_ix, r) => [`Wrote ${r.svg} and ${r.html}: ${r.nodes} nodes on ${r.layers} layers, ${r.width} x ${r.height}${r.claims != null ? `, ${r.claims} claims` : ""}.`];
  }
  else if (o.q === "clusters" || o.q === "cluster") {
    const cc = config.clusters || {};
    const C = buildClusters(m, cc);
    if (o.writeLinks && forward) { const fs2 = writeLinks(path.join(forward, cc.links_dir || "graph.clusters/records"), C.links, cc.author || "by code"); process.stderr.write(`wrote ${fs2.length} link records\n`); }
    if (o.q === "cluster") { q = [...C.exact, ...C.near].find((x) => x.id === o.arg) || null; t = () => renderCluster(C, o.arg); }
    else { q = o.json ? { stats: C.stats, exact: C.exact.filter((x) => x.members > 1), near: C.near.filter((x) => x.members > 1), links: C.links } : C; t = () => renderClusters(C, { near: o.near }); }
  }
  else if (o.q === "chain2") {
    const page = loadPage2(tree, config.chain2 || {});
    if (!page) { process.stderr.write(`no short chain page in ${tree}\n`); return 2; }
    const v = buildPath({ tree, ix, config, forward, runs: runsOf(), milestone: o.milestone, overrides: o.overrides ? JSON.parse(fs.readFileSync(o.overrides, "utf8")) : null, planTree: o.planTree });
    if (v.missing) { process.stderr.write(`no path: ${v.missing}\n`); return 2; }
    const W = buildLegs({ C: buildClusters(m, config.clusters || {}), m, v, tree, forward, config });
    q = compareChain(page, W); t = (_ix, R) => renderChain2(R);
  }
  else if (o.q === "weak") {
    const v = buildPath({ tree, ix, config, forward, runs: runsOf(), milestone: o.milestone, overrides: o.overrides ? JSON.parse(fs.readFileSync(o.overrides, "utf8")) : null, planTree: o.planTree });
    if (v.missing) { process.stderr.write(`no path: ${v.missing}\n`); return 2; }
    const C = buildClusters(m, config.clusters || {});
    q = buildLegs({ C, m, v, tree, forward, config });
    if (o.json) q = { ...q, legs: q.legs.map(({ downstreamTasks, ...l }) => l) };
    t = (_ix, W) => renderWeak(W, { all: o.all, runs: runsOf() });
    if (o.qualifiesProposal) {
      // the rule of 2026-12-19 against the rule before it: qualifies counted against, drafts and bare choices weighed
      const W0 = buildLegs({ C, m, v, tree, forward, config: { ...config, legs: { ...(config.legs || {}), qualifies_support: false, set_aside_drafts: false } } });
      const W1 = q; const after = new Map(W1.legs.map((l) => [l.claim, l]));
      const linkOf = (from, to) => [...m._g.rec.values()].find((r) => r.type === "link" && ["qualifies", "corrects", "contradicts"].includes(r.relation) && r.from && r.from.record === from && r.to && r.to.record === to);
      const qa = W0.legs.filter((l) => l.qualifiesAgainst.length || (after.get(l.claim) || {}).setAside && after.get(l.claim).setAside.length);
      t = () => {
        const L = [`AGAINST, THE RULE OF 2026-12-19 BESIDE THE RULE BEFORE IT: ${LEG_RULES.find((r) => r[0] === "against")[1]}. Legs on the route to ${v.target}: ${W1.legs.length}. Superseded experiments: ${W1.supersededExperiments.join(", ") || "none"}.`,
          `${W0.legs.filter((l) => l.qualifiesAgainst.length).length} legs counted a "qualifies" link against before (${W0.legs.reduce((n, l) => n + l.qualifiesAgainst.length, 0)} links); links set aside now: ${W1.legs.reduce((n, l) => n + l.setAside.length, 0)}; qualifies now support with scope: ${W1.legs.reduce((n, l) => n + l.scoped.length, 0)}.`];
        for (const l of qa) {
          const a = after.get(l.claim);
          L.push(`  ${l.claim} → ${l.tasks.join(", ")}: ${l.colour} → ${a ? a.colour : "?"}${a && a.colour !== l.colour ? ` [${a.why}]` : " (unchanged)"}`);
          for (const x of uniq([...l.qualifiesAgainst, ...(a ? a.setAside : [])])) {
            const mm = /(?:^|: )(\S+) (qualifies|corrects|contradicts) (\S+)/.exec(x); const lk = mm ? linkOf(mm[1], mm[3]) : null;
            const how = a && a.setAside.includes(x) ? "set aside (superseded draft or bare choice)" : a && a.scoped.includes(x) ? "support with scope" : "against";
            L.push(`    ${how}: ${x}${lk && lk.because ? ` | scope: ${cut(lk.because, 200)}` : ""}`);
          }
        }
        const counts = (W) => { const c = {}; for (const l of W.legs) c[l.colour] = (c[l.colour] || 0) + 1; return ORDER.map((k) => `${c[k] || 0} ${k}`).join(", "); };
        L.push(`COLOURS BEFORE: ${counts(W0)}`, `COLOURS AFTER:  ${counts(W1)}`);
        return L;
      };
    }
  }
  else if (o.q === "claim") {
    const cc = { ...(config.clusters || {}), ...(config.picture || {}) };
    const C = buildClusters(m, cc);
    const ids = findClaim(C, o.arg, cc);
    if (!ids.length) { process.stderr.write(`no claim ${o.arg}\n`); return 2; }
    const Ds = ids.map((id) => drill(C, m, { claim: id, tree, forward, cfg: cc }));
    const upTo = LEVELS.indexOf(o.level || "claim");
    const cutD = (D) => Object.fromEntries(LEVELS.filter((_, i) => i <= upTo).map((k) => [k, D[k]]));
    q = Ds.length === 1 ? cutD(Ds[0]) : Ds.map(cutD);
    t = () => Ds.flatMap((D, i) => [...(i ? [""] : []), ...renderDrill(D, o.level || "claim")]);
  }
  else if (o.q === "short") { q = buildShort({ tree, ix, config, forward }); t = (_ix, v) => renderShort(v); }
  else if (o.q === "step") { const v = buildShort({ tree, ix, config, forward }); q = v.steps.find((x) => x.n === Number(o.arg)) || null; t = () => renderStep(v, o.arg, m); }
  else if (o.q === "orphans") { q = qOrphans(ix, taskListOf(m, config, forward)); t = tOrphans; }
  else if (o.q === "since") { q = qSince(ix, o.arg, [...m._g.fields.map((f) => ({ tag: f.tag, dir: f.dir })), ...(forward ? [{ tag: "forward", dir: forward }] : [])]); t = tSince; }
  else {
    q = { stores: counts(m, E), edges: E.length, forward: m.forward, wrote: o.write && forward ? path.join(forward, config.graph_file || "graph.jsonl") : null };
    t = (_ix, c) => [`GRAPH: ${c.edges} edges${c.wrote ? `, written to ${c.wrote}` : ""}. Cited copies: ${c.forward.cited.copies}, ${c.forward.cited.heldByAStore} held by a store and counted there, ${c.forward.cited.onlyAsCopy} only as a copy.`,
      ...Object.entries(c.stores).flatMap(([s, v]) => [wrap(`${s}: ${v.nodeCount} nodes (${Object.entries(v.nodes).map(([k, n]) => `${n} ${k}`).join(", ")}); ${v.edgeCount} edges (${Object.entries(v.edges).map(([k, n]) => `${n} ${k}`).join(", ")})`)])];
  }
  process.stdout.write(o.json ? JSON.stringify(q, null, 1) + "\n" : t(ix, q).join("\n") + "\n");
  return 0;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) process.exitCode = main(process.argv.slice(2));
