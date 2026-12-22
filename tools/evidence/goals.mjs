// The goals tree, top down, by code: the meta-goal and its constraints as the mission file states them, any Goal,
// Approach or Method declaration on record (proposals marked as such), the plan's publication milestones as its
// progress measures with their ledger tables computed from the claims ledger, readiness, tasks and legs. Nothing
// here is written by hand; every count is computed from the tree and the stores given.
import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { leanIndex } from "./clusters.mjs";
import { loadPage2 } from "./chain2.mjs";
import { leanStanding } from "./leanviews.mjs";
import { attachExperiments, studyOfTask, sinceHarvest, ATTACH_RULE, TASK_RULE } from "./study.mjs";
import { taskIndex } from "./task.mjs";
import { buildWhy, renderWhy } from "./why.mjs";
import { marks, STAGES } from "./stages.mjs";
import { renderTaskRuns } from "./runs.mjs";
import { closeoutLine } from "./closeout.mjs";

// a task's exit: its plan row's deliverable, in its own words, with the place
export function exitOf(v, id) { const t = v && v.all.find((x) => x.id === id); return t && t.title ? { at: `${v.planFile}:${t.line}`, text: cut(t.title, 400) } : null; }

const uniq = (a) => [...new Set(a)];
const git = (dir, args) => { try { return execFileSync("git", ["-C", dir, ...args], { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"], maxBuffer: 1 << 28 }).trim(); } catch { return null; } };
const read = (f) => (fs.existsSync(f) ? fs.readFileSync(f, "utf8") : null);
const cut = (s, n) => { s = String(s ?? "").replace(/\s+/g, " ").trim(); return s.length > n ? s.slice(0, n - 1) + "…" : s; };

// the meta-goal, its commitments and refusals, from the mission file (config goals.mission)
export function parseMission(text, file) {
  if (!text) return null;
  const lines = text.split("\n");
  const i = lines.findIndex((l) => /Meta-Goal\s+M-1/.test(l));
  if (i < 0) return null;
  let j = i; let statement = lines[i]; while (lines[j + 1] && lines[j + 1].trim() && !/^\s*-/.test(lines[j + 1])) statement += " " + lines[++j].trim();
  const commitments = [];
  for (let k = j + 1; k < lines.length && !/^## /.test(lines[k]); k++) { const m = /^-\s+\*\*([^*]+?):?\*\*:?\s*(.*)/.exec(lines[k]); if (m) { let t = m[2]; while (lines[k + 1] && /^\s{2,}\S/.test(lines[k + 1])) t += " " + lines[++k].trim(); commitments.push({ name: m[1].replace(/:$/, ""), text: t, line: k + 1 }); } }
  const r0 = lines.findIndex((l) => /^##\s+Structural refusals/i.test(l));
  const refusals = [];
  if (r0 >= 0) for (let k = r0 + 1; k < lines.length && !/^## /.test(lines[k]); k++) { const m = /^-\s+(.*)/.exec(lines[k]); if (m) { let t = m[1]; while (lines[k + 1] && /^\s{2,}\S/.test(lines[k + 1])) t += " " + lines[++k].trim(); refusals.push({ text: t.replace(/;$/, ""), line: k + 1 }); } }
  const quote = /CIRIS Meta-Goal M-1:\s*(.*)/.exec(statement);
  return { file, line: i + 1, statement: quote ? quote[1].trim() : statement.trim(), commitments, refusals };
}
export function parseDimensions(text) { const m = text ? /`meta_dimension`:\s*one of ([^;\n]+)/.exec(text) : null; return m ? [...m[1].matchAll(/`([a-z]+)`/g)].map((x) => x[1]) : []; }

// Goal, Approach and Method declarations: signed rows in the registry or rows, and proposals under the forward store
export function declarations(tree, forward, cfg = {}) {
  const signed = [];
  for (const d of cfg.declaration_dirs || ["standard/registry", "standard/rows"]) {
    const dir = path.join(tree, d); if (!fs.existsSync(dir)) continue;
    for (const f of fs.readdirSync(dir)) { if (!/\.json$/.test(f)) continue; const t = read(path.join(dir, f)); if (t && /"meta_dimension"|"family"\s*:\s*"(goal|approach|method)[:"]/.test(t)) signed.push({ file: path.join(d, f) }); }
  }
  const proposals = [];
  const gd = forward ? path.join(forward, cfg.goals_dir || "goals") : null;
  if (gd && fs.existsSync(gd)) for (const f of fs.readdirSync(gd).sort()) if (/\.json$/.test(f)) { try { const j = JSON.parse(read(path.join(gd, f))); for (const g of Array.isArray(j) ? j : [j]) proposals.push({ ...g, file: path.join(path.basename(forward), cfg.goals_dir || "goals", f) }); } catch { /* unreadable */ } }
  return { signed, proposals };
}

// the claims ledger: one row per claim, its paper from the source column
export function parseLedger(text) {
  const rows = [];
  let header = null;
  text.split("\n").forEach((l, i) => {
    if (!l.trim() || l.startsWith("#")) return;
    const c = l.split("\t");
    if (!header) { header = c; return; }
    const o = Object.fromEntries(header.map((h, k) => [h, c[k] ?? ""]));
    const src = o.source || ""; const pm = /^papers\/([IVX]+)\.md(?::(\d+))?/.exec(src);
    rows.push({ ...o, paper: pm ? pm[1] : null, paperLine: pm && pm[2] ? Number(pm[2]) : null, ledgerLine: i + 1 });
  });
  return rows;
}
export const STATUSES = ["PROVED", "NARROWER", "RUN", "ABSENT", "OWED"];
export function tally(rows) { const t = { rows: rows.length }; for (const s of STATUSES) t[s] = rows.filter((r) => r.status === s).length; return t; }

// milestones from the plan's table: id, title, total, tasks added, evidence required and its papers
export function parseMilestoneTable(text) {
  const out = [];
  for (const [i, l] of text.split("\n").entries()) {
    const m = /^\|\s*(M\d)\s*·\s*([^|]+)\|\s*(\d+)\s*\|([^|]*)\|(.*)\|\s*$/.exec(l);
    if (m) out.push({ id: m[1], title: m[2].trim(), total: Number(m[3]), adds: m[4].trim(), evidence: m[5].trim(), papers: uniq([...m[5].matchAll(/\(papers\/([IVX]+)\.md\)/g)].map((x) => x[1])), line: i + 1 });
  }
  return out;
}

export function buildGoals({ tree, forward, v, W, config, legsByTask, m: model = null, S = null, runs = null }) {
  const cfg = config.goals || {};
  const missionFile = cfg.mission || "engine/MISSION.md";
  const mission = parseMission(read(path.join(tree, missionFile)), missionFile);
  const dims = parseDimensions(read(path.join(tree, cfg.schema || "study/read/SCHEMA_REVIEW.md")));
  const decl = declarations(tree, forward, cfg);
  const gantt = read(path.join(v.tree, (config.path || {}).plan || "GANTT.md")) || "";
  const table = parseMilestoneTable(gantt);
  const ledgerFile = cfg.ledger || "papers/CLAIMS.tsv";
  const ledger = parseLedger(read(path.join(tree, ledgerFile)) || "");
  const lx = leanIndex(tree, config.clusters || {});
  const page = loadPage2(tree, config.chain2 || {});
  const chainSets = page && page.leanParse ? (() => {
    const lean = read(path.join(tree, page.lean)) || "";
    const core = uniq([...page.proved].flatMap((l) => l.theorems)), read_ = uniq(page.read.flatMap((l) => l.theorems)), ruled = uniq(page.ruled.flatMap((l) => l.theorems)), ident = uniq(page.identified.flatMap((r) => r.theorems || []));
    void lean; return { core, read: read_, ruled, ident };
  })() : null;
  const short = (t) => String(t).split(".").pop();
  const inSet = (thm, set) => set && thm && set.some((x) => short(x) === short(thm));
  // which ledger rows changed under them: the row's line last changed (git blame) before its Lean file last changed
  const blame = (() => { const out = git(tree, ["blame", "--line-porcelain", "--", ledgerFile]); if (!out) return null; const m = new Map(); let ln = 0, t = 0; for (const l of out.split("\n")) { const h = /^[0-9a-f]{40} \d+ (\d+)/.exec(l); if (h) ln = Number(h[1]); const a = /^committer-time (\d+)/.exec(l); if (a) { t = Number(a[1]); m.set(ln, t); } } return m; })();
  const fileTime = new Map();
  const timeOf = (f) => { if (!fileTime.has(f)) { const s = git(tree, ["log", "-1", "--format=%ct", "--", f]); fileTime.set(f, s ? Number(s) : null); } return fileTime.get(f); };
  const rowView = (r) => {
    const thm = ((r.lean || "").match(/[A-Z][\w]*\.[A-Za-z_][\w'.]*/) || [])[0] || null;
    const at = thm ? lx.where.get(thm) || lx.where.get(thm.split(".").slice(-2).join(".")) || null : null;
    const leanFile = at ? at.split(":")[0] : null;
    const changed = blame && leanFile && blame.get(r.ledgerLine) && timeOf(leanFile) ? timeOf(leanFile) > blame.get(r.ledgerLine) : null;
    return { id: r.id, paper: r.paper, kind: r.kind, status: r.status, claim: r.claim, lean: r.lean, theorem: thm, at, notFound: !!thm && !at, changed,
      chain: chainSets && thm ? (inSet(thm, chainSets.core) ? "core" : inSet(thm, chainSets.ident) ? "proved and identified" : inSet(thm, chainSets.read) ? "read" : inSet(thm, chainSets.ruled) ? "ruled" : null) : null, note: r.note };
  };
  const rowsByPaper = new Map(); for (const r of ledger) if (r.paper) { if (!rowsByPaper.has(r.paper)) rowsByPaper.set(r.paper, []); rowsByPaper.get(r.paper).push(rowView(r)); }
  const papers = [...rowsByPaper.keys()].sort((a, b) => romanToInt(a) - romanToInt(b)).map((p) => {
    const rs = rowsByPaper.get(p); const t = tally(rs);
    return { paper: p, ...t, core: rs.filter((r) => r.status === "PROVED" && r.chain === "core").length, identified: rs.filter((r) => r.status === "PROVED" && r.chain === "proved and identified").length, notFound: rs.filter((r) => r.notFound).length, changed: rs.filter((r) => r.changed).length, rows_: rs };
  });
  // readiness: every task a milestone adds needs nothing outside the milestone, or only tasks already met; a
  // per-result check (its row's own words) starts on what exists, and its later part is counted where it says
  const byId = new Map(v.all.map((t) => [t.id, t]));
  const met = (id) => /^met\b/.test((byId.get(id) || { standing: { words: "" } }).standing.words);
  const milestones = table.map((m) => {
    const vm = v.milestones.find((x) => x.id === m.id) || { added: [] };
    const beyond = !vm.id || !!vm.shownOnly;
    // a part that needs a later milestone's task (the plan's own "reaching past", e.g. F10c needs B16) is that part's
    // later work: counted where its requirement is, not a blocker of this milestone
    const later = (vm.past || []).map((x) => x.split(" ")[0]);
    const own = (vm.added || []).filter((id) => byId.has(id));
    const inside = new Set(own);
    // readiness, two separate things: STARTABLE (its tasks that can start today: every requirement met, or none, or a
    // per-result check that starts on what exists) and what remains to MEET it. Ready to go: its first tasks (those
    // needing nothing inside it) are all startable, so nothing outside it blocks them, and at least one task is.
    // a requirement is out of the way when it is met or run (a frozen stake run with every gating gate green; runs.mjs)
    const isRun = (id) => !!(runs && runs.isRun(id));
    const done = (id) => /^(met|done)\b/.test((byId.get(id) || { standing: { words: "" } }).standing.words) || isRun(id);
    const metIds = own.filter((id) => /^(met|done)\b/.test(byId.get(id).standing.words));
    const runIds = own.filter(isRun);
    const startable = own.filter((id) => !done(id) && (byId.get(id).perResult || byId.get(id).requires.every(done)));
    const first = own.filter((id) => !later.includes(id) && !byId.get(id).requires.some((r) => inside.has(r)));
    const blockers = first.filter((id) => !done(id) && !startable.includes(id)).flatMap((id) => byId.get(id).requires.filter((r) => !done(r)).map((r) => `${id} needs ${r}`));
    const inside_ = own.filter((id) => !later.includes(id)).flatMap((id) => byId.get(id).requires.filter((r) => !inside.has(r) && !done(r)).map((r) => `${id} needs ${r}`));
    const laterParts = uniq([...later.filter((x) => own.includes(x)).map((x) => (vm.past || []).find((y) => y.startsWith(x + " "))), ...v.all.filter((t) => t.perResultOf && own.includes(t.perResultOf)).map((t) => `${t.id} (at layer ${t.layer})`)]);
    const rs = m.papers.flatMap((p) => (rowsByPaper.get(p) || []));
    const t = tally(rs);
    const checks = own.filter((id) => byId.get(id).perResult);
    const ready = !beyond && startable.length > 0 && !blockers.length;
    const remaining = own.filter((id) => !metIds.includes(id));
    const legs = own.map((id) => ({ id, legs: legsByTask ? (legsByTask.get(id) || []) : [] }));
    const audit = rs.filter((r) => r.status === "PROVED" || r.status === "NARROWER").map((r) => ({ paper: r.paper, id: r.id, theorem: r.theorem, at: r.at }));
    const statement = rs.filter((r) => r.status === "ABSENT").map((r) => ({ paper: r.paper, id: r.id, claim: r.claim, note: r.note }));
    const replay = rs.filter((r) => r.status === "RUN").map((r) => ({ paper: r.paper, id: r.id, file: r.lean, note: r.note }));
    const owed = rs.filter((r) => r.status === "OWED").map((r) => ({ paper: r.paper, id: r.id, claim: r.claim }));
    const files = uniq(audit.map((x) => x.at && x.at.split(":")[0]).filter(Boolean));
    const st = files.map((f) => leanStanding({ tree, target: path.basename(f), cacheFile: path.join(path.dirname(new URL(import.meta.url).pathname), "lean_builds.json") }));
    const leanFiles = { total: files.length, imported: st.filter((x) => x.imported).length, built: st.filter((x) => x.built && x.built.state === "built").length, sorry: st.filter((x) => x.sorry).length, notImported: st.filter((x) => x.imported === false).map((x) => x.file) };
    const why = beyond ? `beyond the route to ${v.target}: its ${m.total} tasks are not on this path, so readiness is not computed here; ${t.rows} ledger rows`
      : ready ? `ready to go: ${startable.join(", ")} can start today${checks.length ? ` (${checks.join(", ")} per-result checks that start on what exists)` : ""}; its first tasks (${first.join(", ")}) need nothing outside it that is neither met nor run`
      : startable.length ? `not ready to go: ${startable.join(", ")} can start today, but its first tasks are blocked from outside: ${blockers.slice(0, 4).join("; ")}${blockers.length > 4 ? ` (+${blockers.length - 4})` : ""}`
      : `not ready to go: none of its tasks can start today; ${blockers.slice(0, 4).join("; ")}${blockers.length > 4 ? ` (+${blockers.length - 4})` : ""}`;
    const meet = `to meet it: ${remaining.length} of its ${own.length} tasks not met${runs ? ` (${runIds.length} of them run: ${runIds.join(", ") || "none"}; a run is not met)` : ""}${inside_.length ? `, ${inside_.length} requirement${inside_.length === 1 ? "" : "s"} outside it not met` : ""}; ${t.rows} ledger rows: ${t.PROVED} proved in Lean to audit, ${t.ABSENT} with no Lean statement, ${t.RUN} run to replay, ${t.NARROWER} narrower, ${t.OWED} owed${laterParts.length ? `; later parts counted where their words put them: ${laterParts.join(", ")}` : ""}`;
    return { ...m, own, ready, why, meet, startable, run: runIds, met: metIds, first, remaining, outside: inside_, laterParts, ledger: t, blockers, checks, legs, toMeet: { audit, statement, replay, owed, leanFiles }, chain: chainSets ? { core: rs.filter((r) => r.chain === "core").length, identified: rs.filter((r) => r.chain === "proved and identified").length, read: rs.filter((r) => r.chain === "read").length, ruled: rs.filter((r) => r.chain === "ruled").length } : null };
  });
  // our layer under Study's studies: forward experiments by the attachment rule, tasks by the task rule
  const exps = model ? attachExperiments(model, S) : [];
  const TI = model ? taskIndex(model) : null;
  const taskStudy = new Map();
  if (model && S && S.studies) for (const x of v.all) taskStudy.set(x.id, studyOfTask(model, x.id.replace(/·.*$/, ""), exps, S, { papersStudy: cfg.papers_study || null, TI }));
  const since = sinceHarvest(exps, S);
  const rag = (c) => (/green/.test(c) ? "G" : c === "replayed" ? "P" : /amber/.test(c) ? "A" : c === "red" ? "R" : "grey");
  const strengthOf = (ids) => { const c = { G: 0, A: 0, R: 0, grey: 0 }, seen = new Set(); if (legsByTask) for (const id of ids) for (const l of legsByTask.get(id) || []) if (!seen.has(l.claim)) { seen.add(l.claim); c[rag(l.colour)]++; } return c; };
  const studies = S && S.studies ? S.studies.map((st) => {
    const tasks = v.all.filter((x) => (taskStudy.get(x.id) || {}).id === st.id).map((x) => x.id);
    return { ...st, experiments: exps.filter((e) => e.study === st.id).map(({ recs, ...e }) => e), tasks, strength: strengthOf(tasks), milestones: st.id === cfg.papers_study ? milestones.map((x) => x.id) : [] };
  }) : [];
  const G = { runs: runs ? { trees: runs.trees.map((t) => t.label) } : null, mission, dims, decl, milestones, papers, ledgerFile, chain: !!chainSets, tree, S, studies, exps: exps.map(({ recs, ...e }) => e), unattached: exps.filter((e) => !e.study).map((e) => e.id), taskStudy: Object.fromEntries(taskStudy), since: { ...since }, rules: { attach: ATTACH_RULE, task: TASK_RULE } };
  Object.defineProperty(G, "_model", { value: model, enumerable: false });
  Object.defineProperty(G, "_exps", { value: exps, enumerable: false });
  Object.defineProperty(G, "_v", { value: v, enumerable: false });
  Object.defineProperty(G, "_runs", { value: runs, enumerable: false });
  Object.defineProperty(G, "_config", { value: config, enumerable: false });
  return G;
}
function romanToInt(s) { const v = { I: 1, V: 5, X: 10 }; let n = 0; for (let i = 0; i < s.length; i++) { const a = v[s[i]], b = v[s[i + 1]] || 0; n += a < b ? -a : a; } return n; }

const legCount = (legs) => { const c = { G: 0, A: 0, R: 0, grey: 0 }; for (const l of legs || []) c[/green/.test(l.colour) ? "G" : /amber/.test(l.colour) ? "A" : l.colour === "red" ? "R" : "grey"]++; return c; };
const strengthWords = (c) => `${c.G} G, ${c.A} A, ${c.R} R, ${c.grey} grey`;

function renderMilestone(L, G, ms, { down, standing, indent = "    " }) {
  const t = ms.ledger;
  const head = ms.why.startsWith("beyond") ? "not on this route" : ms.ready ? `READY TO GO (${ms.startable.join(", ")})` : "not ready to go";
  L.push(`${indent}${ms.id} ${ms.title} [${ms.papers.join(", ") || "no paper"}]: ${head}`);
  if (!ms.why.startsWith("beyond")) {
    L.push(`${indent}  STARTABLE: ${ms.startable.length ? ms.startable.join(", ") : "none today"}. ${ms.why.replace(/^(not )?ready to go: /, "")}`);
    if (G._runs) L.push(`${indent}  RUN (frozen stake run, every gating gate green; in ${G._runs.trees.map((t) => t.label).join(" + ")}): ${ms.run.length ? ms.run.map((id) => `${id} (${G._runs.words(id)})`).join("; ") : "none"}`);
    for (const c of (G._runs && G._runs.closeouts || []).filter((x) => x.milestone === ms.id)) L.push(`${indent}  ${closeoutLine(c)}`);
    L.push(`${indent}  TO MEET: ${ms.meet.replace(/^to meet it: /, "")}${ms.chain && (ms.chain.core + ms.chain.identified) ? `; ${ms.chain.core} rows in the short chain's core, ${ms.chain.identified} proved and identified` : ""}`);
  } else L.push(`${indent}  ${ms.why}`);
  if (down === ms.id || down === "all") {
    L.push(`${indent}  evidence required: ${cut(ms.evidence.replace(/\[([IVX]+)\]\([^)]*\)/g, "$1"), 220)}`);
    L.push(`${indent}  tasks it adds: ${ms.legs.map(({ id, legs }) => `${id}${standing ? ` [${standing(id)}]` : ""} (legs ${strengthWords(legCount(legs))})`).join("; ")}`);
    if (G._runs) for (const id of ms.own) L.push(...renderTaskRuns(id, G._runs, { exit: exitOf(G._v, id), indent: indent + "    " }));
    const tm = ms.toMeet;
    L.push(`${indent}  to meet it: ${tm.audit.length} proofs to audit, ${tm.statement.length} claims with no Lean statement, ${tm.replay.length} computations to replay, ${tm.owed.length} owed`);
    if (tm.leanFiles) L.push(`${indent}    the proofs' Lean files: ${tm.leanFiles.total}, ${tm.leanFiles.imported} in the root import list (built by CI's Lean job with the root), ${tm.leanFiles.built} built here (--lean-standing cache), ${tm.leanFiles.sorry} with sorry, ${tm.leanFiles.notImported.length} not imported${tm.leanFiles.notImported.length ? `: ${tm.leanFiles.notImported.join(", ")}` : ""}`);
    for (const p of uniq(tm.audit.map((x) => x.paper))) L.push(`${indent}    ${p}: audit ${tm.audit.filter((x) => x.paper === p).map((x) => `${x.id} (${x.theorem ? `${x.theorem}${x.at ? ` at ${x.at}` : ", not in the tree"}` : "no theorem named"})`).join("; ")}`);
    for (const x of tm.statement) L.push(`${indent}    ${x.paper}: no Lean statement: ${x.id}, ${cut(x.claim, 70)}`);
    for (const x of tm.replay) L.push(`${indent}    ${x.paper}: replay ${x.id} from ${x.file}${x.note && x.note !== "-" ? ` (${cut(x.note, 50)})` : ""}`);
    for (const x of tm.owed) L.push(`${indent}    ${x.paper}: owed ${x.id}, ${cut(x.claim, 70)}`);
  }
}

export function renderGoals(G, { down = null, standing = null, legsByTask = null, stagesByTask = null } = {}) {
  const L = [];
  const S = G.S;
  // a task: its WHY block
  if (down && G._v && G._v.all.some((x) => x.id === down)) {
    return renderWhy(buildWhy({ S, G, v: G._v, t: down, m: G._model, exps: G._exps, tree: G.tree, config: G._config || {}, stages: stagesByTask ? stagesByTask.get(down) : null }));
  }
  if (S && !S.missing) {
    L.push(`STUDY: CIRISStudy at ${S.commit || "?"}, its page data built ${S.built || "?"}; read only (${Object.values(S.files).join(", ")}). Study's words for its levels: mission, study, round, finding, statement, confidence.`);
    L.push(`M-1 (Study ${S.files.studies} meta, ${S.meta.name}${S.meta.at ? `, ${S.meta.at}` : ""}): "${S.meta.says}"`);
    const mi = S.mission;
    L.push(`MISSION ${mi.id}: ${mi.name} (${mi.repo}; Study read it at ${String(mi.at || "?").slice(0, 8)}${mi.atTime ? `, committed ${mi.atTime}` : ""})`);
    L.push(`  why: "${mi.why}"`, `  how: "${mi.how}"`);
  } else L.push(`STUDY: ${S && S.missing ? S.missing : "no CIRISStudy harness found above the store given"}`);
  const m = G.mission;
  if (m) {
    L.push(`  CONSTRAINTS (${m.file}): ${m.commitments.length} commitments, ${m.refusals.length} structural refusals`);
    for (const c of m.commitments) L.push(`    ${c.name} (${m.file}:${c.line}): ${cut(c.text, 110)}`);
    if (down === "refusals") for (const r of m.refusals) L.push(`    refuses (${m.file}:${r.line}): ${cut(r.text, 110)}`);
    else L.push(`    refusals: ${m.refusals.length} (--goals --down refusals)`);
  }
  const d = G.decl;
  L.push(`  GOAL, APPROACH, METHOD: ${d.signed.length ? `${d.signed.length} declaration(s) on record: ${d.signed.map((x) => x.file).join(", ")}` : "none is signed"}`);
  for (const p of d.proposals) L.push(`    ${String(p.status || "proposed").toUpperCase() === "SIGNED" ? "SIGNED" : "PROPOSED, not signed"} (${p.file}): ${cut(p.goal || p.text || "", 100)}${p.meta_dimension ? ` [${p.meta_dimension}]` : ""}${p.approach ? `; approach: ${cut(p.approach, 60)}` : ""}${p.method ? `; method: ${cut(p.method, 50)}` : ""}`);
  if (stagesByTask) L.push(`STAGES (the programme's six, computed from what is on record; a node can hold several; --stage NAME gives each rule and its evidence): ${STAGES.join(", ")}`);
  L.push("TWO COLUMNS, NEVER MERGED. Confidence is Study's, set by its code: how far the checks reach (high, medium, low, none yet; an answer has the confidence of its weakest point). Strength is ours, set by legs.mjs: what the claim rests on (G proved, or proved and identified; A thin, amended or with something against; R owed or nothing on record; grey an identification or ruling with nothing proved).");
  if (G.studies.length) {
    L.push(`STUDIES (Study's ${G.studies.length} under the mission, in its order; below each, our layer: milestone, task, leg, strength)`);
    for (const st of G.studies) {
      const bc = Object.entries(st.byConf).map(([k, n]) => `${n} ${k}`).join(", ");
      L.push(`  ${st.id}: "${st.asks}"`);
      L.push(`    Study: answer so far "${st.answer}" | confidence: ${st.confWords} | ${st.reports} reports (${st.reportsRead} read), ${st.statements} statements (${bc || "none"}), ${st.since || "?"} to ${st.to || "?"}`);
      L.push(`    ours: strength ${strengthWords(st.strength)} (legs of the ${st.tasks.length} task${st.tasks.length === 1 ? "" : "s"} under it)${stagesByTask && st.tasks.length ? `; stages, tasks at each: ${STAGES.map((k) => `${k} ${st.tasks.filter((id) => (stagesByTask.get(id) || {})[k] && stagesByTask.get(id)[k].on).length}`).join(" · ")}` : ""}`);
      if (st.milestones.length) { L.push(`    MILESTONES (the papers are this study's; ledger rows from ${G.ledgerFile})`); for (const ms of G.milestones) renderMilestone(L, G, ms, { down, standing, indent: "      " }); }
      if (st.experiments.length) L.push(`    forward experiments (${st.experiments.length}): ${st.experiments.map((e) => `${e.id}${e.tasks.length && e.tasks.length <= 4 ? ` [${e.tasks.join(", ")}]` : e.tasks.length ? ` [${e.tasks.length} tasks]` : ""}`).join("; ")}`);
      if (st.tasks.length) {
        if (down === st.id) for (const id of st.tasks) { const legs = legsByTask ? legsByTask.get(id) || [] : []; const why = (G.taskStudy[id] || {}).by; L.push(`      ${id}${standing ? ` [${standing(id)}]` : ""}: legs ${strengthWords(legCount(legs))}${stagesByTask && stagesByTask.get(id) ? ` | ${marks(stagesByTask.get(id))}` : ""}; by ${why}`); for (const l of legs.slice(0, 6)) L.push(`        ${l.colour}: ${cut(l.says || l.claim, 90)} (${l.claim})`); }
        else L.push(`    tasks (${st.tasks.length}): ${st.tasks.join(", ")}  (--goals --down ${st.id} for each with its legs and stages)`);
      }
    }
    L.push(`RULES: ${G.rules.attach}. And ${G.rules.task}.`);
    L.push(`FITS NO STUDY: ${G.unattached.length ? G.unattached.join(", ") : "none"}`);
    const H = G.since;
    if (H && H.atTime) {
      const n = H.experiments.reduce((a, x) => a + x.newer, 0);
      L.push(`SINCE STUDY'S LAST HARVEST (Study read CIRISHolon at ${String(H.at).slice(0, 8)}, committed ${H.atTime}): ${H.experiments.length} forward experiments hold ${n} records found after it`);
      for (const x of H.experiments) L.push(`  ${x.id}: ${x.newer} of ${x.records} records, last ${x.last}; under ${x.study || "no study"}`);
    }
  } else {
    L.push("MILESTONES (the plan's progress measures; ledger rows from the papers each cites)");
    for (const ms of G.milestones) renderMilestone(L, G, ms, { down, standing, indent: "  " });
  }
  if (!down) L.push(`(--goals --down M1 opens a milestone, --down holon-unify a study's tasks with their legs, --down A9a a task's WHY block)`);
  return L;
}

export function renderPapers(G) {
  const L = [`PAPERS (from ${G.ledgerFile} in ${G.tree}; counts by code)`, "paper | rows | proved | narrower | run | absent | owed | proved in the chain's core / proved and identified | theorem not in the tree | Lean file changed since the row"];
  for (const p of G.papers) L.push(`${p.paper} | ${p.rows} | ${p.PROVED} | ${p.NARROWER} | ${p.RUN} | ${p.ABSENT} | ${p.OWED} | ${G.chain ? `${p.core} / ${p.identified}` : "no short chain page in the tree"} | ${p.notFound} | ${p.changed}`);
  return L;
}
export function renderPaper(G, id, legsByTheorem, readers) {
  const p = G.papers.find((x) => x.paper === id);
  if (!p) return [`no paper ${id} in the ledger`];
  const L = [`PAPER ${id}: ${p.rows} ledger rows`];
  for (const r of p.rows_) L.push(`  ${r.id} [${r.kind}, ${r.status}] ${cut(r.claim, 70)} | ${r.theorem ? `${r.theorem}${r.at ? "" : " (not in the tree)"}` : r.lean}${r.chain ? ` | chain: ${r.chain}` : ""}${r.changed ? " | its Lean file changed since the row" : ""}${legsByTheorem && r.theorem && legsByTheorem.get(r.theorem.split(".").pop()) ? ` | legs: ${legsByTheorem.get(r.theorem.split(".").pop()).join(", ")}` : ""}`);
  if (readers) L.push("", "READERS' PROPOSALS (study/forward/papers_reevaluation.json; not records):", ...readers.filter((x) => x.paper === id || !x.paper).slice(0, 20).map((x) => `  ${x.row || x.id || ""}: ${cut(x.proposal || x.text || JSON.stringify(x), 150)}`));
  return L;
}
