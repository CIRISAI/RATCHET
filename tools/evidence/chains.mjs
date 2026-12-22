#!/usr/bin/env node
// Evidence chains from CIRISStudy's harvested records (ciris/study/0, stores of ciris/study-store/0),
// checked against a CIRISHolon tree. Design: tools/evidence/DESIGN.md. Node only, no dependencies.
// It reads; it writes nothing into the store or the tree.
//
//   node tools/evidence/chains.mjs                  the focus milestone, task by task
//   node tools/evidence/chains.mjs --all            every milestone and task
//   node tools/evidence/chains.mjs --task <id>      every chain of one task, in full
//   node tools/evidence/chains.mjs --json           everything, machine-readable
//   node tools/evidence/chains.mjs --html <out>     one self-contained page
//   --store <field folder>   default: config store_default from the repository root, or STUDY_STORE
//   --tree <CIRISHolon>      default: the git top level here
//   --config <file>          default: tools/evidence/config.json

import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const sha256 = (buf) => crypto.createHash("sha256").update(buf).digest("hex");
const hexOf = (d) => (typeof d === "string" ? d.replace(/^sha-256:/, "") : d && d.value ? d.value : null);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const readJson = (p) => JSON.parse(fs.readFileSync(p, "utf8"));
const exists = (p) => fs.existsSync(p);
const tsv = (p) => {
  if (!exists(p)) return null;
  const [head, ...rows] = fs.readFileSync(p, "utf8").replace(/\n$/, "").split("\n");
  const cols = head.split("\t");
  return rows.map((l) => Object.fromEntries(l.split("\t").map((v, i) => [cols[i], v])));
};
const push = (m, k, v) => { if (!m.has(k)) m.set(k, []); m.get(k).push(v); };
const plural = (n, one, many = one + "s") => `${n} ${n === 1 ? one : many}`;

export const ORDER_RULE = [
  "Nothing about it waits for a person: no comparison, link or tie of it is in the disputed lists (an objection nobody has checked holds a statement back).",
  "No statement of another experiment corrects or contradicts it.",
  "Its strength: proved, then measured, then open, then wager.",
  "A comparison of its own rule is sealed before the result and met.",
  "Its experiment was run again and still holds.",
  "A statement of a different experiment repeats it, supports it or tests it.",
  "Every number on its line was found firmly in a kept file.",
  "Every file it names by digest is in the tree today with that digest.",
  "Its tie to the task: premise or test, then limit, then lesson, then background, then no tie.",
];
export const ORDER_TEXT = "Chains are ordered lexicographically by nine recorded properties, each yes before no: " +
  ORDER_RULE.map((r, i) => `(${i + 1}) ${r}`).join(" ") + " Ties go to more agreeing links, then the statement's id. There is no weighted score.";

export const LEGEND = [
  ["statement", "What a report says, in other words, with its conditions and a quote code found at the place given. It says what the report says, not that it is so."],
  ["harvested", "The day the statement was written from a finished record. Every statement here was written after its result, so none is a prediction. Only a comparison sealed before is a rule staked before its result."],
  ["found", "When the result the statement rests on was put on record."],
  ["strength", "Measured: somebody looked and reported what they found. Open: a conclusion not settled. Proved: a proof a machine or a person can check (none here)."],
  ["tie (use)", "Says a statement bears on a task, as premise, test, limit, lesson or background. It says where to read. It is not a finding."],
  ["comparison", "Sets a result beside the rule its plan staked. Met says the result is what the rule expected; it never says the claim is true. The readers leaned toward met, so a count of met is the most it could be."],
  ["sealed", "Before: the plan was on record before the result. After: the rule was amended after the result, and is tentative. Unknown: the order could not be read."],
  ["no answer favoured", "A rule that names its outcomes and favours none is not a prediction. It has no met or missed, only the outcome that came (its verdict)."],
  ["link", "Ties statements of two experiments: one repeats, supports, tests, qualifies, corrects or contradicts the other."],
  ["waits for a person", "Refused twice by readers, now in a disputed list for the research lead. Not in the store as settled."],
  ["kept file", "A file of data kept with the report. A number found there firmly (chance of luck at most 0.05, or sharing words) is traced; one found only by chance is weak."],
  ["stands", "Worked out each time, never stored: a record stands unless a rests_on ground fails or a recant or withdraw row names it."],
  ["the seven things", "What bank.tsv looks for in an experiment: plan before result, a plan naming its task, a rule with every answer and its chance and runs, a report saying which answer came, every number in a kept file, the full commit and command, and when the run started and ended."],
];

const BANK = [
  ["sealed", "plan on record before the result"], ["serves", "plan names its task"], ["rules", "rule lists every answer, its chance and runs"],
  ["answer", "report says which answer came"], ["numbers", "every number in a kept file"], ["rerun", "full commit and command to run again"], ["times", "start and end times"],
];
const ROLE_RANK = { premise: 0, test: 0, limit: 1, lesson: 2, background: 3 };
const STRENGTH_RANK = { proved: 0, measured: 1, open: 2, wager: 3 };

// ---------------------------------------------------------------- loading

function findStudyRoot(dir) {
  let d = path.resolve(dir);
  for (;;) {
    if (exists(path.join(d, "format", "study.schema.json"))) return d;
    const up = path.dirname(d);
    if (up === d) return null;
    d = up;
  }
}

function loadField(dir, tag) {
  const st = path.join(dir, "store");
  const records = [];
  for (const f of fs.readdirSync(path.join(st, "records")).sort()) {
    if (!f.endsWith(".json")) continue;
    const buf = fs.readFileSync(path.join(st, "records", f));
    const r = JSON.parse(buf.toString("utf8"));
    records.push({ ...r, _digest: sha256(buf), _field: tag, _file: f });
  }
  const experiments = new Map();
  const ed = path.join(st, "experiments");
  for (const f of exists(ed) ? fs.readdirSync(ed).sort() : []) {
    if (!f.endsWith(".json")) continue;
    const buf = fs.readFileSync(path.join(ed, f));
    const e = JSON.parse(buf.toString("utf8"));
    experiments.set(e.id, { ...e, _digest: sha256(buf), _field: tag, _path: `experiments/${f}` });
  }
  const lines = (p) => (exists(p) ? fs.readFileSync(p, "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l)) : []);
  const files = lines(path.join(st, "files.jsonl"));
  const rows = lines(path.join(st, "rows.jsonl"));
  const waiting = lines(path.join(st, "waiting.jsonl"));
  const traced = tsv(path.join(dir, "traced.tsv")) || [];
  const bank = tsv(path.join(dir, "bank.tsv")) || [];
  const source = exists(path.join(dir, "source.json")) ? readJson(path.join(dir, "source.json")) : null;
  return { dir, tag, records, experiments, files, rows, waiting, traced, bank, source };
}

function gitInfo(dir) {
  try {
    const commit = execFileSync("git", ["-C", dir, "rev-parse", "HEAD"], { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }).trim();
    const dirty = execFileSync("git", ["-C", dir, "status", "--porcelain", "--untracked-files=no"], { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }).split("\n").filter(Boolean).length;
    return { commit, dirty };
  } catch { return { commit: null, dirty: null }; }
}

function treeFiles(tree) {
  try { return execFileSync("git", ["-C", tree, "ls-files"], { encoding: "utf8", maxBuffer: 1 << 28, stdio: ["ignore", "pipe", "ignore"] }).split("\n").filter(Boolean); }
  catch {
    const out = [];
    const walk = (d, rel) => { for (const e of fs.readdirSync(d, { withFileTypes: true })) { if (e.name === ".git") continue; const r = rel ? rel + "/" + e.name : e.name; if (e.isDirectory()) walk(path.join(d, e.name), r); else out.push(r); } };
    walk(tree, "");
    return out;
  }
}

// ---------------------------------------------------------------- the build

// The places an "at" names, in order. Forms seen: "<repo> <commit> <path>", "<path>", "<path> at <commit>, section 2",
// "<path> at <commit>; the same bytes as <path> at <commit>", "<path>, not committed; copied to <dir>/".
export function placesOfAt(at) {
  const s = String(at || "").trim();
  const t = s.split(/\s+/);
  if (t.length >= 3 && /^[0-9a-f]{7,40}$/.test(t[1]) && /\//.test(t[0])) return [{ path: t.slice(2).join(" "), commit: t[1] }];
  const out = [];
  const re = /([A-Za-z0-9_.-]+(?:\/[A-Za-z0-9_.-]+)*\/?)/g;
  let m, lastFile = null;
  const toks = [];
  while ((m = re.exec(s))) toks.push({ tok: m[1], end: re.lastIndex });
  for (let i = 0; i < toks.length; i++) {
    const tok = toks[i].tok;
    const isDir = tok.endsWith("/") && tok.includes("/");
    const isFile = !isDir && /\.[A-Za-z0-9]+$/.test(tok) && (tok.includes("/") || /\.(md|json|jsonl|tsv|txt|log|wat|wasm|rs|lean|mjs|sh|toml|wgsl|csv)$/.test(tok));
    if (!isFile && !isDir) continue;
    const after = s.slice(toks[i].end, toks[i].end + 14);
    const c = /^\s+at\s+([0-9a-f]{7,40})\b/.exec(after);
    if (isFile) { out.push({ path: tok, commit: c ? c[1] : null }); lastFile = tok; }
    else if (lastFile) out.push({ path: tok + path.basename(lastFile), commit: c ? c[1] : null });
  }
  // "P and Q at C": a commit after the last path applies to the ones before it that have none
  const lastC = [...out].reverse().find((x) => x.commit);
  for (const x of out) if (!x.commit && lastC && out.indexOf(x) < out.indexOf(lastC) && /\band\b/.test(s)) x.commit = lastC.commit;
  return out;
}

// The forward store: <root>/<experiment>/records/*.json, each experiment with an optional cited/ folder of
// copied older records. A copy is counted only where no store holds the record itself.
export function loadForward(root) {
  const out = { root, experiments: [], records: [], cited: [] };
  if (!root || !exists(root)) return out;
  for (const d of fs.readdirSync(root).sort()) {
    const rd = path.join(root, d, "records");
    if (!exists(rd) || !fs.statSync(rd).isDirectory()) continue;
    out.experiments.push(d);
    for (const f of fs.readdirSync(rd).sort()) {
      if (!f.endsWith(".json")) continue;
      const buf = fs.readFileSync(path.join(rd, f));
      out.records.push({ ...JSON.parse(buf.toString("utf8")), _digest: sha256(buf), _field: "forward", _experiment: d, _file: `${d}/records/${f}` });
    }
    const cd = path.join(root, d, "cited");
    for (const f of exists(cd) ? fs.readdirSync(cd).sort() : []) {
      if (!f.endsWith(".json")) continue;
      const buf = fs.readFileSync(path.join(cd, f));
      out.cited.push({ ...JSON.parse(buf.toString("utf8")), _digest: sha256(buf), _field: "cited copy", _citedIn: d, _file: `${d}/cited/${f}` });
    }
  }
  return out;
}

const repoTop = (dir) => { try { return execFileSync("git", ["-C", dir, "rev-parse", "--show-toplevel"], { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }).trim(); } catch { return null; } };

// several forward stores (one per tree): one record id held by several is taken from the copy with the latest
// "found", on a tie from the store given later; experiments are the union
export function loadForwards(roots) {
  const outs = roots.filter(Boolean).map((r) => loadForward(r));
  if (outs.length <= 1) return outs[0] || loadForward(null);
  const byId = new Map(), cited = new Map();
  for (const o of outs) {
    for (const r of o.records) { const h = byId.get(r.id); if (!h || String(r.found || "") >= String(h.found || "")) byId.set(r.id, { ...r, _store: o.root }); }
    for (const r of o.cited) cited.set(`${r._citedIn}\t${r.id}`, r);
  }
  const records = [...byId.values()];
  return { root: outs[0].root, roots: outs.map((o) => o.root), experiments: [...new Set(records.map((r) => r._experiment))].sort(), records, cited: [...cited.values()] };
}

export function build({ store, tree, config, forward = null, forwardMore = [], studyGit = { commit: null }, treeGit = { commit: null } }) {
  const fields = [loadField(store, path.basename(store))];
  for (const a of config.also || []) { const d = path.resolve(store, a); if (exists(path.join(d, "store"))) fields.push(loadField(d, path.basename(d))); }
  const studyRoot = findStudyRoot(store);
  const LUCK = config.luck ?? 0.05;

  const rec = new Map(), exps = new Map(), fileByDigest = new Map();
  for (const f of fields) {
    for (const r of f.records) rec.set(r.id, r);
    for (const [id, e] of f.experiments) exps.set(id, e);
    for (const x of f.files) fileByDigest.set(hexOf(x.digest), { ...x, _field: f });
  }
  const fwd = forwardMore.length ? loadForwards([forward, ...forwardMore]) : loadForward(forward);
  const fwdRepo = forward ? repoTop(forward) : null;
  const fwdRepos = [...new Set([forward, ...forwardMore].filter(Boolean).map(repoTop).filter(Boolean))];
  const dupes = [];
  for (const r of fwd.records) { if (rec.has(r.id)) dupes.push(r.id); else rec.set(r.id, r); }
  const citedCount = { copies: fwd.cited.length, heldByAStore: 0, onlyAsCopy: 0, differ: 0 };
  for (const r of fwd.cited) {
    const held = rec.get(r.id);
    if (held && !held._cited) { citedCount.heldByAStore++; if (held._digest !== r._digest) citedCount.differ++; continue; }
    if (held) continue; // the same copy cited from two experiments
    citedCount.onlyAsCopy++;
    rec.set(r.id, { ...r, _cited: true });
  }
  const statements = [...rec.values()].filter((r) => r.type === "statement");
  const cmpBy = new Map(), linkBy = new Map(), useBy = new Map(), usesByTask = new Map();
  const taskRe = new RegExp(config.task_pattern);
  for (const r of rec.values()) {
    if (r.type === "comparison") push(cmpBy, r.statement.record, r);
    if (r.type === "link") { if (r.from.record) push(linkBy, r.from.record, r); if (r.to.record) push(linkBy, r.to.record, r); }
    if (r.type === "use") {
      const m = taskRe.exec(r.task || "");
      r._task = m ? m[1] : null;
      push(useBy, r.statement.record, r);
      if (r._task) push(usesByTask, r._task, r);
    }
  }
  const tracedBy = new Map();
  for (const f of fields) for (const t of f.traced) push(tracedBy, t.experiment + "\t" + t.line, t);
  const bankBy = new Map();
  for (const f of fields) for (const b of f.bank) bankBy.set(b.experiment, b);
  const rowBy = new Map(), recants = [];
  for (const f of fields) for (const r of f.rows) {
    const p = r.payload || {};
    if (p.record) rowBy.set(p.record, r);
    if (p.type && p.type !== "scores") recants.push(r);
  }
  const waitingRow = new Map();
  for (const f of fields) for (const w of f.waiting) waitingRow.set(w.record, w.why);

  // disputed lists: these records are not in the store; they wait for a person
  const disputed = { byStatement: new Map(), byTask: new Map(), byExperiment: new Map(), lists: [] };
  for (const d of config.disputed || []) {
    const p = studyRoot ? path.join(studyRoot, d.path) : null;
    const rows = p ? tsv(p) : null;
    disputed.lists.push({ path: d.path, record: d.record, found: !!rows, count: rows ? rows.length : 0 });
    for (const row of rows || []) {
      const parts = (row.tie || "").split(" | ");
      const t = Object.fromEntries(d.tie.map((k, i) => [k, parts[i]]));
      const item = { record: d.record, list: d.path, tie: row.tie, first: row.first_made_as || "", objection: row.objection || row.objections_before || "", ...t };
      if (d.record === "comparison") { push(disputed.byStatement, t.statement, item); push(disputed.byExperiment, t.experiment, item); }
      if (d.record === "link") { push(disputed.byStatement, t.a, item); push(disputed.byStatement, t.b, item); }
      if (d.record === "use") { push(disputed.byStatement, t.statement, item); push(disputed.byTask, t.task, item); }
    }
  }

  // the tree: hash once per path
  const treeHash = new Map();
  const inTree = (p) => {
    if (!p) return null;
    if (treeHash.has(p)) return treeHash.get(p);
    const abs = path.join(tree, p);
    const h = exists(abs) && fs.statSync(abs).isFile() ? sha256(fs.readFileSync(abs)) : null;
    treeHash.set(p, h);
    return h;
  };
  const check = (p, digest) => { const h = inTree(p); return { path: p, digest, state: h === null ? "missing" : h === digest ? "match" : "changed" }; };
  // a file named by digest with an "at" (either "<repo> <commit> <path>" or a path): where its bytes are today
  const fwdHash = new Map();
  const inFwd = (p) => {
    if (!fwdRepos.length || !p) return null;
    if (fwdHash.has(p)) return fwdHash.get(p);
    let h = null;
    for (const repo of fwdRepos) { const abs = path.join(repo, p); if (exists(abs) && fs.statSync(abs).isFile()) { h = sha256(fs.readFileSync(abs)); break; } }
    fwdHash.set(p, h);
    return h;
  };
  const pathOfAt = (at) => (placesOfAt(at)[0] || { path: String(at || "").trim() }).path;
  // when the bytes are in neither tree, look at the commit the ref names (git objects only, read only)
  const atHash = new Map();
  const atCommitHash = (commit, p) => {
    const k = commit + ":" + p;
    if (atHash.has(k)) return atHash.get(k);
    let h = null;
    for (const dir of [tree, ...fwdRepos]) {
      if (!dir || h) continue;
      try { h = sha256(execFileSync("git", ["-C", dir, "show", `${commit}:${p}`], { stdio: ["ignore", "pipe", "ignore"], maxBuffer: 1 << 30 })); } catch { /* not there */ }
    }
    atHash.set(k, h);
    return h;
  };
  // every place an "at" names is tried in turn: the tree, the forward worktree, then the commit it names
  const checkFile = (digest, at) => {
    const cands = placesOfAt(at);
    if (!cands.length) return { path: String(at || ""), digest, state: "missing", where: null };
    let first = null;
    for (const { path: p, commit } of cands) {
      const ht = inTree(p), hf = inFwd(p);
      if (ht === digest) return { path: p, digest, commit, state: "match", where: "tree" };
      if (hf === digest) return { path: p, digest, commit, state: "match", where: "forward" };
      const hc = commit ? atCommitHash(commit, p) : null;
      const r = { path: p, digest, commit, where: ht !== null ? "tree" : hf !== null ? "forward" : hc !== null ? `commit ${commit.slice(0, 8)}` : null,
        state: hc === digest ? (ht === null && hf === null ? "match at its commit only" : "match at its commit, changed since") : ht === null && hf === null && hc === null ? (commit ? "missing (its commit is not here either)" : "missing") : "changed" };
      if (!first || (first.state !== r.state && /^match/.test(r.state))) first = /^match/.test(r.state) || !first ? r : first;
    }
    return first;
  };

  // claims.json rows, a ground of another kind: noted only
  const claimPaths = new Set();
  const cp = path.join(tree, config.claim_rows || "standard/rows/claims.json");
  if (exists(cp)) { try { for (const p of Object.values(readJson(cp).names || {})) claimPaths.add(p); } catch { /* unreadable */ } }

  const expOf = (s) => {
    if (s._experiment) return { digest: null, id: s._experiment, exp: null };
    if (s._cited) return { digest: null, id: null, exp: null };
    const run = (s.grounds || []).find((g) => g.role === "run");
    const d = run && run.ref && run.ref.file ? hexOf(run.ref.file) : null;
    const f = d ? fileByDigest.get(d) : null;
    const id = f && f.path ? path.basename(f.path, ".json") : null;
    return { digest: d, id, exp: id ? exps.get(id) : null };
  };
  const stmtExp = new Map();

  const chains = new Map();
  for (const s of statements) {
    const { digest: runDigest, id: expId, exp } = expOf(s);
    if (s._cited) continue;
    stmtExp.set(s.id, expId);
    const src = (s.grounds || []).find((g) => g.role === "source");
    const place = src && src.ref && src.ref.place ? src.ref.place : null;
    const line = place && /line (\d+)/.exec(place.at || "") ? /line (\d+)/.exec(place.at)[1] : null;

    // grounds and evidence
    const grounds = [];
    const evidence = [];
    if (runDigest) {
      const ok = exp && exp._digest === runDigest;
      grounds.push({ role: "run", what: `the experiment record ${exp ? exp._field + "/store/" + exp._path : runDigest.slice(0, 12)}`, state: exp ? (ok ? "match" : "changed") : "missing" });
    }
    if (place) {
      const reportDigest = exp && exp.report === place.path ? exp.report_sha256 : null;
      const c = reportDigest ? check(place.path, reportDigest) : { path: place.path, digest: null, state: inTree(place.path) ? "present, no digest" : "missing" };
      grounds.push({ role: "source", what: `${place.path}, ${place.at}, at ${String(place.commit).slice(0, 8)}`, state: c.state });
      if (reportDigest) evidence.push({ kind: "report", ...c });
    }
    for (const g of s.grounds || []) {
      if (g.role === "run" && runDigest) continue;
      if (g.role === "source" && place && !s._experiment) continue;
      const ref = g.ref || {};
      if (ref.record) grounds.push({ role: g.role, what: `record ${ref.record}`, record: ref.record, state: !rec.has(ref.record) ? "missing" : rec.get(ref.record)._cited ? "held as a cited copy" : "held" });
      else if (ref.file) { const c = checkFile(hexOf(ref.file), ref.at); grounds.push({ role: g.role, what: `${c.path} (${hexOf(ref.file).slice(0, 12)})`, state: /^missing/.test(c.state) ? "missing" : c.state }); evidence.push({ kind: g.role, ...c }); }
      else if (ref.place) grounds.push({ role: g.role, what: `${ref.place.path}, ${ref.place.at}, at ${String(ref.place.commit).slice(0, 8)}`, place: ref.place, state: inTree(ref.place.path) !== null || inFwd(ref.place.path) !== null ? "present" : "missing" });
      else if (ref.row) grounds.push({ role: g.role, what: `row ${hexOf(ref.row) || JSON.stringify(ref.row)}`, state: "pending" });
      else grounds.push({ role: g.role, what: JSON.stringify(ref), state: "" });
    }
    for (const pl of exp && Array.isArray(exp.expected) ? exp.expected : []) if (pl.plan && pl.sha256) evidence.push({ kind: "plan", before: pl.before_the_report, ...check(pl.plan, pl.sha256) });

    // comparisons
    const cmps = (cmpBy.get(s.id) || []).map((c) => {
      const stake = c.stake && c.stake.file ? fileByDigest.get(hexOf(c.stake.file)) : null;
      if (stake && stake.at && !evidence.some((e) => e.path === stake.at && e.digest === hexOf(c.stake.file))) evidence.push({ kind: "stake", ...check(stake.at, hexOf(c.stake.file)) });
      return { id: c.id, clause: c.clause, expected: c.expected, sealed: c.sealed, state: c.state, match: c.match || null, effect: c.effect || null, verdict: c.verdict || null, why: c.why || null, runs: c.runs || null, chance: c.chance && !c.chance.missing ? c.chance : null };
    });

    // links
    const links = (linkBy.get(s.id) || []).map((l) => {
      const refText = (x) => x.record || (x.place ? `${x.place.path}, ${x.place.at}, at ${String(x.place.commit).slice(0, 8)}` : x.file ? `the file ${hexOf(x.file).slice(0, 12)}` : JSON.stringify(x));
      const other = l.from.record === s.id ? refText(l.to) : refText(l.from);
      const o = rec.get(other);
      const otherExp = o ? expOf(o).id : null;
      const towardMe = l.to.record === s.id;
      const agree = ["repeats", "supports", "tests"].includes(l.relation);
      const against = !agree && ["qualifies", "corrects", "contradicts"].includes(l.relation) && (towardMe || l.relation === "contradicts");
      const words = towardMe ? `${other} ${l.relation} this` : `this ${l.relation} ${other}`;
      return { id: l.id, relation: l.relation, other, otherExp, otherSays: o ? o.says : null, towardMe, agree, against, because: l.because, words, differentExperiment: otherExp !== expId };
    });

    // numbers
    const tr = line && expId ? tracedBy.get(expId + "\t" + line) || [] : [];
    const firm = tr.filter((t) => t.how !== "not found" && (Number(t.chance) <= LUCK || (t.shares && t.shares.trim())));
    const notFound = tr.filter((t) => t.how === "not found");
    const numbers = { looked: tr.length, firm: firm.length, weak: tr.length - firm.length - notFound.length, notFound: notFound.length, files: [...new Set(firm.map((t) => t.file))] };

    const disp = disputed.byStatement.get(s.id) || [];
    const bank = expId ? bankBy.get(expId) : null;
    const rerun = exp ? (exp.rerun && exp.rerun.missing ? { done: false, why: exp.rerun.missing } : exp.rerun ? { done: true, what: exp.rerun } : { done: false, why: "no rerun field" }) : { done: false, why: "experiment not found" };
    const rerunHolds = rerun.done && !/fail|differ|not hold/i.test(JSON.stringify(rerun.what));
    const restsOn = (s.grounds || []).filter((g) => g.role === "rests_on").map((g) => g.ref.record);
    const restsMissing = restsOn.filter((r) => !rec.has(r));
    const recanted = recants.filter((r) => JSON.stringify(r).includes(s.id));
    const metBefore = cmps.filter((c) => c.state === "scored" && c.match === "met" && c.sealed === "before");

    const keys = {
      notWaiting: disp.length === 0,
      notCorrected: !links.some((l) => l.against && ["corrects", "contradicts"].includes(l.relation)),
      strength: s.strength || null,
      metBefore: metBefore.length > 0,
      rerunHolds,
      agreedByOther: links.some((l) => l.agree && l.differentExperiment),
      numbersKept: numbers.looked > 0 && numbers.firm === numbers.looked,
      digestsMatch: evidence.length > 0 && evidence.every((e) => e.state === "match") && grounds.every((g) => !["missing", "changed"].includes(g.state)),
    };
    const against = [];
    for (const c of cmps) if (c.match === "missed") against.push(`rule missed: ${c.clause} (expected: ${c.expected})`);
    for (const l of links) if (l.against) against.push(`${l.words}: ${l.because}`);
    for (const d of disp) against.push(`waits for a person: a ${d.record}${d.clause ? ` of the rule "${d.clause}"` : d.task ? ` to task ${d.task}` : ` with ${d.a === s.id ? d.b : d.a}`}${d.first ? `, first made as ${d.first}` : ""}`);
    for (const c of cmps) if (c.sealed !== "before") against.push(`rule "${c.clause}" sealed ${c.sealed}${c.sealed === "after" ? " (tentative)" : ""}`);
    for (const e of evidence) if (e.state !== "match") against.push(`${e.kind} ${e.path} ${e.state === "match at its commit only" ? `is not in the tree checked; at ${String(e.commit).slice(0, 8)} its bytes match` : e.state === "match at its commit, changed since" ? `matches at ${String(e.commit).slice(0, 8)} and differs in the tree today` : /^missing/.test(e.state) ? `is missing from the tree${e.state.includes("commit") ? " and its commit is not in this clone" : ""}` : "differs in the tree today from the digest the store holds"}`);
    for (const g of grounds) if (["missing", "changed"].includes(g.state)) against.push(`${g.role} ground ${g.what} is ${g.state}`);
    if (numbers.notFound) against.push(`${plural(numbers.notFound, "number")} on its line not found in a kept file`);

    chains.set(s.id, {
      id: s.id, field: s._field, says: s.says, when: s.when, about: s.about, kind: s.kind, held: s.held, strength: s.strength || null,
      found: s.found || null, harvested: s.harvested || null, native: s.native || null,
      timing: s.harvested ? `harvested ${s.harvested}, after the result${s.found ? " of " + String(s.found).slice(0, 10) : ""}: not a prediction` : "made at the time",
      experiment: expId, asked: exp ? exp.asked : null, report: place ? `${place.path}, ${place.at}` : null, line,
      grounds, evidence, comparisons: cmps, links, numbers, disputed: disp, bank: bank ? BANK.map(([k, l]) => ({ thing: l, has: bank[k] === "yes", note: bank[k + "_found"] })) : null,
      rerun, stands: recanted.length ? `needs another look: ${recanted.length} recant or withdraw rows name it` : restsMissing.length ? `needs another look: it rests on ${restsMissing.join(", ")}, which no store holds` : restsOn.length ? `stands: the ${plural(restsOn.length, "record")} it rests on are held and none is taken back` : "stands: no rests_on ground and no recant or withdraw row names it",
      row: rowBy.has(s.id) ? "an unsigned study:statement row" : waitingRow.has(s.id) ? "no row: " + waitingRow.get(s.id).join(", ") : "no row",
      claimRow: exp && (claimPaths.has(exp.report) || (Array.isArray(exp.expected) ? exp.expected : []).some((p) => claimPaths.has(p.plan))) ? "a holon:claim row in standard/rows/claims.json cites this experiment's report or plan" : null,
      keys, against,
      agreeCount: links.filter((l) => l.agree && l.differentExperiment).length,
      uses: (useBy.get(s.id) || []).map((u) => ({ id: u.id, task: u._task, role: u.role, why: u.why })),
    });
  }

  const keyVector = (c, role) => [
    c.keys.notWaiting ? 0 : 1, c.keys.notCorrected ? 0 : 1, STRENGTH_RANK[c.strength] ?? 4, c.keys.metBefore ? 0 : 1, c.keys.rerunHolds ? 0 : 1,
    c.keys.agreedByOther ? 0 : 1, c.keys.numbersKept ? 0 : 1, c.keys.digestsMatch ? 0 : 1, role == null ? 4 : ROLE_RANK[role] ?? 4, -c.agreeCount,
  ];
  const order = (list) => list.sort((a, b) => {
    const ka = keyVector(a.chain, a.role), kb = keyVector(b.chain, b.role);
    for (let i = 0; i < ka.length; i++) if (ka[i] !== kb[i]) return ka[i] - kb[i];
    return a.chain.id < b.chain.id ? -1 : a.chain.id > b.chain.id ? 1 : 0;
  });

  // questions, milestones, plan order
  const qpath = path.join(store, config.questions || "questions.json");
  const qfile = exists(qpath) ? readJson(qpath) : { questions: {}, groups: {} };
  const focus = config.focus || {};
  const fpath = focus.order ? path.join(store, focus.order) : null;
  const ffile = fpath && exists(fpath) ? readJson(fpath) : null;
  const groupOf = {};
  for (const [g, v] of Object.entries(qfile.groups || {})) for (const t of v.adds || []) groupOf[t] = g;
  for (const [t, q] of Object.entries(qfile.questions || {})) if (q.group && !groupOf[t]) groupOf[t] = q.group;

  const taskView = (t) => {
    const q = (qfile.questions || {})[t] || (ffile && ffile.questions[t]) || {};
    const ties = usesByTask.get(t) || [];
    const tied = order(ties.filter((u) => chains.has(u.statement.record)).map((u) => ({ chain: chains.get(u.statement.record), role: u.role, why: u.why })));
    const pathExps = new Set((ffile && ffile.questions[t] && ffile.questions[t].experiments) || []);
    for (const x of tied) if (x.chain.experiment) pathExps.add(x.chain.experiment);
    const rules = { met: 0, missed: 0, unclear: 0, noAnswerFavoured: 0, notScored: 0, sealedAfter: 0, sealedUnknown: 0, missedList: [] };
    for (const c of chains.values()) {
      if (!pathExps.has(c.experiment)) continue;
      for (const k of c.comparisons) {
        if (k.state !== "scored") rules.notScored++;
        else if (k.match === "met") rules.met++;
        else if (k.match === "missed") { rules.missed++; rules.missedList.push({ statement: c.id, clause: k.clause, expected: k.expected, sealed: k.sealed }); }
        else if (k.match === "unclear") rules.unclear++;
        else rules.noAnswerFavoured++;
        if (k.sealed === "after") rules.sealedAfter++;
        if (k.sealed === "unknown") rules.sealedUnknown++;
      }
    }
    const waiting = [...(disputed.byTask.get(t) || [])];
    for (const e of pathExps) for (const d of disputed.byExperiment.get(e) || []) waiting.push(d);
    for (const c of chains.values()) if (pathExps.has(c.experiment)) for (const d of c.disputed) if (d.record === "link" && !waiting.includes(d)) waiting.push(d);
    const roles = {};
    for (const u of ties) roles[u.role] = (roles[u.role] || 0) + 1;
    return { id: t, words: q.words || "", group: groupOf[t] || q.group || null, needs: q.needs || [], ties: ties.length, roles, experiments: pathExps.size, rules, waiting: waiting.length, chains: tied };
  };

  const allTasks = Object.keys(qfile.questions || {});
  for (const t of usesByTask.keys()) if (!allTasks.includes(t)) allTasks.push(t);
  const focusTasks = ffile ? Object.keys(ffile.questions) : allTasks.filter((t) => groupOf[t] === focus.group);
  const sections = [{ id: focus.group || "focus", words: focus.words || focus.group, focus: true, tasks: focusTasks.map(taskView) }];
  const rest = allTasks.filter((t) => !focusTasks.includes(t));
  const groups = [...new Set([...(config.group_order || []), ...rest.map((t) => groupOf[t] || "no milestone")])];
  for (const g of groups) {
    const ts = rest.filter((t) => (groupOf[t] || "no milestone") === g);
    if (ts.length) sections.push({ id: g, words: (qfile.groups && qfile.groups[g] && qfile.groups[g].words) || g, focus: false, tasks: ts.map(taskView) });
  }

  // freshness: reports in the tree that the store has not read
  const notHarvested = [];
  const tf = treeFiles(tree);
  const byReport = new Map();
  for (const e of exps.values()) if (e.report) byReport.set(e.report, e);
  for (const f of fields) {
    const src = f.source;
    if (!src || !src.report) continue;
    const pats = src.report.map((p) => new RegExp(p));
    const leave = (src.leave || []).map((p) => new RegExp(p));
    for (const p of tf) {
      if (!pats.some((r) => r.test(p)) || leave.some((r) => r.test(p))) continue;
      const e = byReport.get(p);
      if (!e) notHarvested.push({ path: p, why: "absent from the store" });
      else if (inTree(p) !== e.report_sha256) notHarvested.push({ path: p, why: `changed since it was read (store has ${String(e.report_sha256).slice(0, 12)})` });
    }
  }
  const nhSeen = new Set();
  const notHarvestedU = notHarvested.filter((x) => (nhSeen.has(x.path) ? false : nhSeen.add(x.path)));

  // the files the stores name by digest, checked against the tree today
  const fileCheck = { match: 0, changed: 0, missing: 0, inStore: 0 };
  for (const f of fileByDigest.values()) {
    if (f.repo && f.at) { const c = check(f.at, hexOf(f.digest)); fileCheck[c.state]++; }
    else if (f.path) {
      const e = exps.get(path.basename(f.path, ".json"));
      if (e && e._digest === hexOf(f.digest)) fileCheck.inStore++; else fileCheck.changed++;
    }
  }

  // counts
  const C = [...chains.values()];
  const count = (f) => C.filter(f).length;
  const byStrengthHeld = {};
  for (const c of C) { const k = `${c.kind}, ${c.strength || "no strength"}, ${c.held}`; byStrengthHeld[k] = (byStrengthHeld[k] || 0) + 1; }
  const allCmp = [...rec.values()].filter((r) => r.type === "comparison");
  const groundStates = { run: {}, source: {} };
  for (const c of C) for (const g of c.grounds) if (groundStates[g.role]) groundStates[g.role][g.state] = (groundStates[g.role][g.state] || 0) + 1;
  const harvestedDays = C.map((c) => c.harvested).filter(Boolean).sort();
  const readAt = [...new Set([...exps.values()].map((e) => e.read_at).filter(Boolean))];

  const model = {
    tool: "tools/evidence/chains.mjs",
    forward: { root: forward, experiments: fwd.experiments.length, records: fwd.records.length - dupes.length, sameIdAsAStore: dupes, cited: citedCount },
    store, tree, studyRoot,
    fields: fields.map((f) => ({ tag: f.tag, dir: f.dir, records: f.records.length, experiments: f.experiments.size, rows: f.rows.length, waiting: f.waiting.length, files: f.files.length })),
    studyCommit: studyGit.commit, treeCommit: treeGit.commit, treeDirty: treeGit.dirty, readAt,
    latestHarvested: harvestedDays[harvestedDays.length - 1] || null,
    counts: {
      statements: C.length, byStrengthHeld,
      comparisons: allCmp.length,
      met: allCmp.filter((c) => c.match === "met").length, missed: allCmp.filter((c) => c.match === "missed").length, unclear: allCmp.filter((c) => c.match === "unclear").length,
      sealed: { before: allCmp.filter((c) => c.sealed === "before").length, after: allCmp.filter((c) => c.sealed === "after").length, unknown: allCmp.filter((c) => c.sealed === "unknown").length },
      links: [...rec.values()].filter((r) => r.type === "link").length, uses: [...rec.values()].filter((r) => r.type === "use").length,
      withSomethingAgainst: count((c) => c.against.length > 0),
      waitingForAPerson: count((c) => !c.keys.notWaiting),
      harvestedAfter: count((c) => !!c.harvested),
      groundStates, fileCheck, recantRows: recants.length,
      keys: {
        notWaiting: count((c) => c.keys.notWaiting), notCorrected: count((c) => c.keys.notCorrected), measured: count((c) => c.strength === "measured"),
        metBefore: count((c) => c.keys.metBefore), rerunHolds: count((c) => c.keys.rerunHolds), agreedByOther: count((c) => c.keys.agreedByOther),
        numbersKept: count((c) => c.keys.numbersKept), digestsMatch: count((c) => c.keys.digestsMatch),
      },
    },
    disputedLists: disputed.lists,
    orderRule: ORDER_RULE, orderText: ORDER_TEXT, legend: LEGEND,
    sections, notHarvested: notHarvestedU,
    chains: Object.fromEntries(C.map((c) => [c.id, c])),
  };
  Object.defineProperty(model, "_g", { enumerable: false, value: { rec, exps, fileByDigest, fields, fwd, fwdRepo, checkFile, inTree, inFwd, pathOfAt, placesOfAt, usesByTask, disputed, qfile, keyVector, order, taskView, expOf } });
  return model;
}

// ---------------------------------------------------------------- words

export function hasWords(c) {
  const has = [], lacks = [];
  (c.keys.notWaiting ? has : lacks).push(c.keys.notWaiting ? "nothing waiting" : "something waits for a person");
  if (!c.keys.notCorrected) lacks.push("a correction against it");
  has.push(c.strength || "no strength");
  (c.keys.metBefore ? has : lacks).push("a rule sealed before and met");
  (c.keys.rerunHolds ? has : lacks).push("a rerun");
  (c.keys.agreedByOther ? has : lacks).push(c.keys.agreedByOther ? `agreement from ${plural(c.agreeCount, "statement")} of other experiments` : "agreement from another experiment");
  if (!c.numbers.looked) lacks.push("numbers traced on its line"); else (c.keys.numbersKept ? has : lacks).push(c.keys.numbersKept ? "its numbers in a kept file" : `its numbers in a kept file (${c.numbers.firm} of ${c.numbers.looked})`);
  (c.keys.digestsMatch ? has : lacks).push("digests matching the tree");
  const against = c.against.length ? `; ${plural(c.against.length, "thing")} against it` : "";
  return has.join(", ") + (lacks.length ? "; lacks " + lacks.join(", ") : "") + against;
}

export function keyWords(c, role) {
  const w = [];
  w.push(c.keys.notWaiting ? "nothing waiting" : "WAITS for a person");
  if (!c.keys.notCorrected) w.push("CORRECTED or contradicted");
  w.push(c.strength || "no strength");
  w.push(c.keys.metBefore ? "a rule sealed before and met (met is at most)" : "no rule sealed before and met");
  w.push(c.keys.rerunHolds ? "run again, holds" : "not run again");
  w.push(c.keys.agreedByOther ? `agreed by ${plural(c.agreeCount, "statement")} of other experiments` : "no other experiment agrees");
  w.push(c.numbers.looked ? (c.keys.numbersKept ? "its numbers in a kept file" : `numbers: ${c.numbers.firm} of ${c.numbers.looked} in a kept file`) : "no numbers traced on its line");
  w.push(c.keys.digestsMatch ? "digests match the tree" : "a digest does not match the tree");
  if (role !== undefined) w.push(role ? `tie: ${role}` : "no tie");
  return w.join("; ");
}

function wrap(text, width, indent, hang = indent) {
  const words = String(text).split(/\s+/).filter(Boolean);
  const lines = [];
  let cur = "";
  const pre = () => (lines.length ? hang : indent);
  for (const w of words) {
    if (cur && (pre() + cur + " " + w).length > width) { lines.push(pre() + cur); cur = w; }
    else cur = cur ? cur + " " + w : w;
  }
  if (cur) lines.push(pre() + cur);
  return lines.join("\n");
}

const rulesLine = (r) => `rules on its path: met ${r.met} at most, missed ${r.missed}, unclear ${r.unclear}, no answer favoured ${r.noAnswerFavoured}, not scored ${r.notScored}` +
  (r.sealedAfter || r.sealedUnknown ? ` (sealed after ${r.sealedAfter}, order unknown ${r.sealedUnknown})` : "");
const rolesText = (roles) => Object.entries(roles).map(([k, v]) => `${v} ${k}`).join(", ") || "none";

function mainAgainst(t) {
  const parts = [];
  if (t.rules.missed) parts.push(`${plural(t.rules.missed, "rule")} missed on its path, first: "${t.rules.missedList[0].clause}" (${t.rules.missedList[0].statement})`);
  const top = t.chains.slice(0, 3).flatMap((x) => x.chain.links.filter((l) => l.against).map((l) => `${x.chain.id}: ${l.words}`));
  if (top.length) parts.push(top[0]);
  if (t.waiting) parts.push(`${t.waiting} waiting for a person`);
  return parts.join("; ") || "nothing recorded against it";
}

export function chainText(c, role, why, W = 100) {
  const L = [];
  L.push(wrap(`${c.id} (${c.kind}, ${c.strength || "no strength"}, ${c.held}): ${c.says}`, W, "      ", "        "));
  L.push(wrap(`When: ${c.when}`, W, "        ", "          "));
  L.push(wrap(`Found ${String(c.found || "unknown").slice(0, 10)}; ${c.timing}. ${c.stands}.`, W, "        ", "          "));
  if (role) L.push(wrap(`Tie: ${role}. ${why || ""}`, W, "        ", "          "));
  for (const k of c.comparisons) {
    const res = k.match ? `${k.match}${k.match === "met" ? " (at most)" : ""}` : k.state === "scored" ? `no answer favoured, came: ${k.verdict}` : k.state;
    L.push(wrap(`Rule "${k.clause}", sealed ${k.sealed}: expected ${k.expected} Result: ${res}${k.runs ? `, runs ${k.runs.finished} of ${k.runs.planned}` : ""}.`, W, "        ", "          "));
  }
  for (const l of c.links) L.push(wrap(`${l.against ? "AGAINST: " : ""}${l.words}${l.otherExp ? ` (${l.otherExp})` : ""}: ${l.because}`, W, "        ", "          "));
  for (const d of c.disputed) L.push(wrap(`WAITS for a person: ${d.record} ${d.tie}`, W, "        ", "          "));
  L.push(wrap(`Evidence: ${c.grounds.map((g) => `${g.role}: ${g.what} [${g.state}]`).join("; ")}${c.evidence.filter((e) => e.kind !== "report").length ? "; " + c.evidence.filter((e) => e.kind !== "report").map((e) => `${e.kind} ${e.path} [${e.state}]`).join("; ") : ""}.`, W, "        ", "          "));
  L.push(wrap(`Numbers on its line: ${c.numbers.looked ? `${c.numbers.firm} found in a kept file, ${c.numbers.weak} weakly, ${c.numbers.notFound} not found` : "none traced"}. Run again: ${c.rerun.done ? "yes" : "no (" + c.rerun.why + ")"}.` +
    (c.bank ? ` Its experiment has ${c.bank.filter((b) => b.has).length} of the seven things${c.bank.some((b) => b.has) ? ": " + c.bank.filter((b) => b.has).map((b) => b.thing).join(", ") : ""}.` : "") + (c.claimRow ? ` ${c.claimRow}.` : ""), W, "        ", "          "));
  L.push(wrap(`Keys: ${keyWords(c, role ?? null)}`, W, "        ", "          "));
  return L.join("\n");
}

function header(m) {
  const n = m.counts;
  const L = [];
  L.push("EVIDENCE CHAINS FROM CIRISSTUDY'S HARVESTED RECORDS");
  L.push(`Store: ${m.store} (${m.fields.map((f) => `${f.tag}: ${f.records} records, ${f.experiments} experiments`).join("; ")}), CIRISStudy at ${m.studyCommit ? m.studyCommit.slice(0, 12) : "an unknown commit"}.`);
  L.push(`The store was read from CIRISHolon at ${m.readAt.map((x) => x.slice(0, 12)).join(", ") || "an unknown commit"}; latest harvested ${m.latestHarvested}. Tree checked: ${m.tree} at ${m.treeCommit ? m.treeCommit.slice(0, 12) : "no commit"}${m.treeDirty ? `, ${m.treeDirty} tracked file(s) changed` : ""}.`);
  L.push(`Statements: ${n.statements} (${Object.entries(n.byStrengthHeld).map(([k, v]) => `${v} ${k}`).join("; ")}). All ${n.harvestedAfter === n.statements ? "" : n.harvestedAfter + " of them "}were harvested after their results: none is a prediction.`);
  L.push(`Comparisons: ${n.comparisons} (met ${n.met} at most, missed ${n.missed}, unclear ${n.unclear}; sealed before ${n.sealed.before}, after ${n.sealed.after}, unknown ${n.sealed.unknown}). Links ${n.links}, ties ${n.uses}. Recant or withdraw rows: ${n.recantRows}.`);
  const g = n.groundStates;
  L.push(`Grounds: run ${Object.entries(g.run).map(([k, v]) => `${v} ${k}`).join(", ")}; source ${Object.entries(g.source).map(([k, v]) => `${v} ${k}`).join(", ")}. Files the stores name by digest, against the tree today: ${n.fileCheck.match} match, ${n.fileCheck.changed} changed since, ${n.fileCheck.missing} missing (and ${n.fileCheck.inStore} experiment records in the store).`);
  L.push(`Something against it: ${n.withSomethingAgainst} statements. Waiting for a person: ${n.waitingForAPerson} statements, from ${m.disputedLists.map((d) => `${d.count} in ${d.path}${d.found ? "" : " (not found)"}`).join(", ")}.`);
  L.push(`Not harvested yet: ${m.notHarvested.length} report(s) in the tree are absent from the store or changed since it read them; none has a chain.`);
  return L;
}

export function renderText(m, opts = {}) {
  const W = 100;
  const L = header(m).map((l) => wrap(l, W, "", "  "));
  L.push(wrap("A statement says what a report says, not that it is so. Met never says a claim is true, and the readers leaned toward met: every met count is the most it could be. A tie says where to read, not a finding. Nothing here says a question is answered.", W, ""));
  L.push("");
  if (opts.task) {
    const t = m.sections.flatMap((s) => s.tasks).find((x) => x.id === opts.task);
    if (!t) { L.push(`No task ${opts.task} in the questions.`); return L.join("\n") + "\n"; }
    L.push(`TASK ${t.id} (${t.group || "no milestone"}): ${t.words}`);
    L.push(wrap(`Needs first: ${t.needs.join(", ") || "nothing"}. Ties: ${t.ties} (${rolesText(t.roles)}). Experiments on its path: ${t.experiments}. ${rulesLine(t.rules)}. Waiting for a person: ${t.waiting}.`, W, "  ", "    "));
    if (!t.chains.length) L.push("  Nothing tied to it on record.");
    t.chains.forEach((x, i) => { L.push(""); L.push(`  ${i + 1}.`); L.push(chainText(x.chain, x.role, x.why, W)); });
    if (t.rules.missedList.length) { L.push(""); L.push("  Rules missed on its path:"); for (const r of t.rules.missedList) L.push(wrap(`${r.statement}: "${r.clause}", sealed ${r.sealed}; expected ${r.expected}`, W, "    ", "      ")); }
    L.push(""); L.push(wrap("Order. " + m.orderText, W, ""));
    return L.join("\n") + "\n";
  }
  const secs = opts.all ? m.sections : m.sections.slice(0, 1);
  for (const s of secs) {
    L.push(wrap(`${s.id.toUpperCase()}: ${s.words}`, W, "", "  "));
    const tied = s.tasks.filter((t) => t.chains.length);
    L.push(wrap(`${plural(s.tasks.length, "task")}: ${tied.length} with statements tied to them, ${s.tasks.length - tied.length} with none. Strongest chain per task: ${tied.filter((t) => t.chains[0].chain.keys.notWaiting && t.chains[0].chain.keys.metBefore).length} with nothing waiting and a rule sealed before and met (at most); ${tied.filter((t) => t.chains[0].chain.keys.agreedByOther).length} agreed by another experiment. Rules missed on the tasks' paths: ${s.tasks.reduce((a, t) => a + t.rules.missed, 0)} (a rule on several paths counts on each).`, W, "", "  "));
    for (const t of s.tasks) {
      L.push(wrap(`${t.id} ${t.words} | ties ${t.ties} (${rolesText(t.roles)}); ${t.experiments} experiments; ${rulesLine(t.rules)}; waiting ${t.waiting}`, W, "  ", "      "));
      if (!t.chains.length) { L.push("      Nothing tied to it on record."); continue; }
      for (const x of t.chains.slice(0, opts.top ?? 2)) {
        const c = x.chain;
        const says = c.says.length > 150 ? c.says.slice(0, c.says.lastIndexOf(" ", 147)) + " ... (--task " + t.id + " gives it whole)" : c.says;
        L.push(wrap(`+ ${c.id} [${x.role}] ${says}`, W, "      ", "          "));
        L.push(wrap(`has: ${hasWords(c)}`, W, "          ", "          "));
      }
      L.push(wrap(`- against or owed: ${mainAgainst(t)}`, W, "      ", "          "));
    }
    L.push("");
  }
  if (!opts.all) L.push(`Other milestones: ${m.sections.slice(1).map((s) => `${s.id} ${s.tasks.length} tasks`).join(", ")} (--all shows them).`);
  if (m.notHarvested.length) { L.push(""); L.push("NOT HARVESTED YET (no chain is given for these):"); for (const x of m.notHarvested.slice(0, opts.all ? Infinity : 15)) L.push(`  ${x.path}: ${x.why}`); if (!opts.all && m.notHarvested.length > 15) L.push(`  ... ${m.notHarvested.length - 15} more (--all)`); }
  L.push(""); L.push(wrap("Order. " + m.orderText, W, ""));
  L.push(""); L.push("TERMS");
  for (const [t, d] of m.legend) L.push(wrap(`${t}: ${d}`, W, "  ", "    "));
  return L.join("\n") + "\n";
}

// ---------------------------------------------------------------- HTML

function chainHtml(c, role, why) {
  const cmp = c.comparisons.map((k) => `<li>Rule “${esc(k.clause)}”, sealed <b>${esc(k.sealed)}</b>. Expected: ${esc(k.expected)} Result: <b>${k.match ? esc(k.match) + (k.match === "met" ? " (at most)" : "") : k.state === "scored" ? "no answer favoured; came: " + esc(k.verdict) : esc(k.state)}</b>${k.runs ? `, runs ${esc(k.runs.finished)} of ${esc(k.runs.planned)}` : ""}${k.why ? `. Why: ${esc(k.why)}` : ""}</li>`).join("");
  const links = c.links.map((l) => `<li class="${l.against ? "bad" : ""}">${l.against ? "<b>Against:</b> " : ""}${esc(l.words)}${l.otherExp ? ` <span class="sub">(${esc(l.otherExp)})</span>` : ""}: ${esc(l.because)}${l.otherSays ? `<br><span class="sub">The other says: ${esc(l.otherSays)}</span>` : ""}</li>`).join("");
  const disp = c.disputed.map((d) => `<li class="bad">Waits for a person: a ${esc(d.record)}, <code>${esc(d.tie)}</code>${d.first ? `, first made as <code>${esc(d.first)}</code>` : ""}${d.objection ? `. Objection: ${esc(d.objection)}` : ""}</li>`).join("");
  const ev = [...c.grounds.map((g) => `<li>${esc(g.role)} ground: ${esc(g.what)} <span class="${["missing", "changed"].includes(g.state) ? "bad" : "ok"}">${esc(g.state)}</span></li>`),
    ...c.evidence.filter((e) => e.kind !== "report").map((e) => `<li>${esc(e.kind)}: <code>${esc(e.path)}</code> <span class="${e.state === "match" ? "ok" : "bad"}">${esc(e.state)}</span></li>`)].join("");
  const bank = c.bank ? `<p>Its experiment has ${c.bank.filter((b) => b.has).length} of the seven things: ${c.bank.map((b) => `${b.has ? "✓" : "✗"} ${esc(b.thing)}`).join("; ")}.</p>` : "";
  return `<details class="chain" data-text="${esc([c.id, c.says, c.experiment, role].join(" ").toLowerCase())}"><summary><code>${esc(c.id)}</code>${role ? ` <span class="role">${esc(role)}</span>` : ""} ${esc(c.says)}${c.against.length ? ` <span class="bad">(${plural(c.against.length, "thing")} against)</span>` : ""}</summary>
<p class="keys">${esc(keyWords(c, role ?? null))}</p>
<p>${esc(c.kind)}, ${esc(c.strength || "no strength")}, ${esc(c.held)}. When: ${esc(c.when)}</p>
<p>Found ${esc(String(c.found || "unknown").slice(0, 10))}; ${esc(c.timing)}. ${esc(c.stands)}. Report: <code>${esc(c.report)}</code>.</p>
${role ? `<p>Tie: ${esc(role)}. ${esc(why || "")}</p>` : ""}
${cmp ? `<h5>Its rules</h5><ul>${cmp}</ul>` : "<p class=sub>No rule of a plan is compared with it.</p>"}
${links ? `<h5>Links with other experiments</h5><ul>${links}</ul>` : ""}
${disp ? `<h5>Waiting for a person</h5><ul>${disp}</ul>` : ""}
<h5>Evidence</h5><ul>${ev}</ul>
<p>Numbers on its line: ${c.numbers.looked ? `${c.numbers.firm} found in a kept file, ${c.numbers.weak} weakly, ${c.numbers.notFound} not found${c.numbers.files.length ? ` (${c.numbers.files.map((f) => `<code>${esc(f)}</code>`).join(", ")})` : ""}` : "none traced"}. Run again: ${c.rerun.done ? "yes" : "no, " + esc(c.rerun.why)}.</p>
${bank}${c.claimRow ? `<p>${esc(c.claimRow)}.</p>` : ""}<p class="sub">Row: ${esc(c.row)}.</p></details>`;
}

export function renderHtml(m) {
  const n = m.counts;
  const secs = m.sections.map((s) => `<section><h2>${esc(s.id)}: ${esc(s.words)}</h2>${s.tasks.map((t) => {
    const best = t.chains.slice(0, 3).map((x) => `<li><code>${esc(x.chain.id)}</code> <span class="role">${esc(x.role)}</span> ${esc(x.chain.says)}</li>`).join("");
    return `<details class="task" data-text="${esc([t.id, t.words, ...t.chains.map((x) => x.chain.id + " " + x.chain.says)].join(" ").toLowerCase())}">
<summary><b>${esc(t.id)}</b> ${esc(t.words)} <span class="sub">· ties ${t.ties} · met ${t.rules.met} at most · missed ${t.rules.missed} · waiting ${t.waiting}</span></summary>
<p>Needs first: ${esc(t.needs.join(", ") || "nothing")}. Ties: ${t.ties} (${esc(rolesText(t.roles))}). Experiments on its path: ${t.experiments}. ${esc(rulesLine(t.rules))}. Waiting for a person: ${t.waiting}.</p>
${t.chains.length ? `<h4>Strongest on record</h4><ol>${best}</ol><p><b>Against or owed:</b> ${esc(mainAgainst(t))}</p><h4>Every chain tied to it, in order</h4>${t.chains.map((x) => chainHtml(x.chain, x.role, x.why)).join("\n")}` : "<p>Nothing tied to it on record.</p>"}
${t.rules.missedList.length ? `<h4>Rules missed on its path</h4><ul>${t.rules.missedList.map((r) => `<li><code>${esc(r.statement)}</code>: “${esc(r.clause)}”, sealed ${esc(r.sealed)}. Expected: ${esc(r.expected)}</li>`).join("")}</ul>` : ""}
</details>`;
  }).join("\n")}</section>`).join("\n");
  const head = header(m).slice(1).map((l) => `<p>${esc(l)}</p>`).join("");
  return `<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Evidence chains from CIRISStudy's records</title>
<style>
:root{color-scheme:light dark;--bg:#fff;--fg:#1a1a1a;--mut:#555;--line:#d0d0d0;--ok:#0b6b2e;--bad:#a4161a;--code:#f3f3f3;--tag:#e8eef8}
@media (prefers-color-scheme:dark){:root{--bg:#121212;--fg:#ececec;--mut:#b0b0b0;--line:#3a3a3a;--ok:#6fd08c;--bad:#ff8a80;--code:#1f1f1f;--tag:#23304a}}
body{margin:0 auto;max-width:62rem;padding:1rem;background:var(--bg);color:var(--fg);font:16px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
h1{font-size:1.4rem}h2{font-size:1.15rem;margin-top:1.6rem}h4{margin:.8rem 0 .2rem}h5{margin:.6rem 0 .1rem;font-size:.95rem}
code{font:.86em ui-monospace,Menlo,Consolas,monospace;background:var(--code);padding:0 .2em;overflow-wrap:anywhere}
.sub,.keys{color:var(--mut);font-size:.9em}.ok{color:var(--ok)}.bad{color:var(--bad)}
.role{background:var(--tag);border-radius:3px;padding:0 .3em;font-size:.85em}
details{border:1px solid var(--line);border-radius:4px;padding:.35rem .6rem;margin:.4rem 0}
details.chain{margin-left:.5rem}summary{cursor:pointer}
input{font:inherit;width:100%;box-sizing:border-box;padding:.4rem;margin:.5rem 0;border:1px solid var(--line);background:var(--bg);color:var(--fg)}
dl dt{font-weight:600}dl dd{margin:0 0 .5rem 1rem}
</style></head><body>
<h1>Evidence chains from CIRISStudy's harvested records</h1>
<p><b>${n.statements} statements</b>, all harvested after their results, so none is a prediction. ${n.comparisons} rules compared: met ${n.met} at most, missed ${n.missed}. ${n.withSomethingAgainst} statements have something against them, shown beside them. ${n.waitingForAPerson} wait for a person. Below, by milestone and task: what is on record, the strongest chains, and what is against or owed.</p>
<p class="sub">A statement says what a report says, not that it is so. Met never says a claim is true, and the readers leaned toward met. A tie says where to read. Nothing here says a question is answered.</p>
<label for="q">Filter by task, statement id or words</label>
<input id="q" type="search" placeholder="for example: B4, cone, hand8" autocomplete="off">
${secs}
<h2>Not harvested yet</h2><p>${m.notHarvested.length} report(s) in the tree are absent from the store or changed since it read them. None is given a chain.</p>${m.notHarvested.length ? `<details><summary>List them</summary><ul>${m.notHarvested.map((x) => `<li><code>${esc(x.path)}</code>: ${esc(x.why)}</li>`).join("")}</ul></details>` : ""}
<h2>Where this was read</h2>${head}
<h2>The order</h2><ol>${m.orderRule.map((r) => `<li>${esc(r)}</li>`).join("")}</ol><p class="sub">Each yes before no. Ties go to more agreeing links, then the id. No weighted score.</p>
<h2>Terms</h2><dl>${m.legend.map(([t, d]) => `<dt>${esc(t)}</dt><dd>${esc(d)}</dd>`).join("")}</dl>
<p class="sub">Written by <code>${esc(m.tool)}</code>; every number on this page is counted from the records.</p>
<script>
const q=document.getElementById("q");
q.addEventListener("input",()=>{const v=q.value.trim().toLowerCase();
for(const el of document.querySelectorAll("details.task")){const hit=v===""||el.dataset.text.includes(v);el.hidden=!hit;if(v&&hit)el.open=true;}});
</script>
</body></html>
`;
}

// ---------------------------------------------------------------- command line

function main(argv) {
  const o = { all: false, task: null, json: false, html: null, store: null, tree: null, config: path.join(HERE, "config.json") };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--all") o.all = true;
    else if (a === "--json") o.json = true;
    else if (["--task", "--question"].includes(a)) o.task = argv[++i];
    else if (a === "--html") o.html = argv[++i];
    else if (a === "--store") o.store = argv[++i];
    else if (a === "--tree") o.tree = argv[++i];
    else if (a === "--config") o.config = argv[++i];
    else if (a === "-h" || a === "--help") { process.stdout.write(fs.readFileSync(fileURLToPath(import.meta.url), "utf8").split("\n").slice(1, 15).map((l) => l.replace(/^\/\/ ?/, "")).join("\n") + "\n"); return 0; }
    else { process.stderr.write(`unknown argument: ${a}\n`); return 2; }
  }
  const config = readJson(o.config);
  let root;
  try { root = execFileSync("git", ["rev-parse", "--show-toplevel"], { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }).trim(); } catch { root = process.cwd(); }
  const tree = path.resolve(o.tree || root);
  let store = path.resolve(o.store || process.env.STUDY_STORE || path.resolve(root, config.store_default));
  if (!o.store && !process.env.STUDY_STORE && !exists(path.join(store, "store", "records"))) {
    // in a worktree, the repository root is the main checkout's
    try {
      const common = execFileSync("git", ["rev-parse", "--path-format=absolute", "--git-common-dir"], { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }).trim();
      store = path.resolve(path.dirname(common), config.store_default);
    } catch { /* keep the first */ }
  }
  if (!exists(path.join(store, "store", "records"))) { process.stderr.write(`no store at ${store} (give --store or STUDY_STORE)\n`); return 2; }
  const m = build({ store, tree, config, studyGit: gitInfo(store), treeGit: gitInfo(tree) });
  if (o.html) fs.writeFileSync(o.html, renderHtml(m));
  if (o.json) {
    // the tasks name their chains by id; each chain is given once, under chains
    const slim = { ...m, sections: m.sections.map((s) => ({ ...s, tasks: s.tasks.map((t) => ({ ...t, chains: t.chains.map((x) => ({ statement: x.chain.id, role: x.role, why: x.why })) })) })) };
    process.stdout.write(JSON.stringify(slim) + "\n");
  }
  else process.stdout.write(renderText(m, o));
  return 0;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) process.exitCode = main(process.argv.slice(2));
