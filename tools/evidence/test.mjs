// Tests of tools/evidence/chains.mjs on a small fixture: a fake Study (format marker, a field store,
// a disputed list) and a fake CIRISHolon tree, written to a temporary folder.
// Run: node tools/evidence/test.mjs
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import crypto from "node:crypto";
import { execFileSync } from "node:child_process";
import { build, renderText, renderHtml, keyWords } from "./chains.mjs";
import { picture } from "./picture.mjs";
import { buildClusters, numberKey } from "./clusters.mjs";
import { weighLeg, tiesOf } from "./legs.mjs";
import { leanIndex } from "./clusters.mjs";
import { leanLint, hypothesesView, leanStanding, misfitView, proseTheorems } from "./leanviews.mjs";
import { buildTask, renderTask, resolveTheorem, refLabel, lessonsOf, misfitRegistry } from "./task.mjs";
import { parsePage2, parseLean2, identificationOf, compareChain } from "./chain2.mjs";
import { cutWords, fitWords, cutClause, conclusionLabel, buildBrief, renderBrief } from "./brief.mjs";
import { parseLedger, tally, parseMilestoneTable, parseMission, buildGoals, renderGoals } from "./goals.mjs";
import { readStudy, studyRootOf, attachExperiments, studyOfTask, sinceHarvest } from "./study.mjs";
import { buildWhy, renderWhy } from "./why.mjs";
import { stageContext, stagesOf, marks, parseBackpass, STAGES } from "./stages.mjs";
import { predictions, renderPredictions, kindOf } from "./predictions.mjs";
import { buildAppendix, renderAppendix, parsePaper, bodyCounts, reproductionOf, questionOf, texCode } from "./appendix.mjs";
import { execFileSync as xfs } from "node:child_process";
import { taskPicture, lanePicture, bigPicture, whereLine, RAG, RAG_TINT } from "./taskpic.mjs";
import { laneOf } from "./picture.mjs";
import { applyOverrides, parsePlan, buildPlan, layers as planLayers, buildPath, renderPath } from "./path.mjs";
import { buildShort, renderShort, renderStep, parseTheorem } from "./short.mjs";
import { load, qTask, qRecord, qFile, qTheorem, qFalls, qOrphans, qSince, counts, writeGraph, tTask, tRecord, tFile, tTheorem, tFalls, tOrphans, tSince } from "./graph.mjs";
import { checkLanded, land, settingsOf, regionOf, bodyOf, spliceAppendix, stampOf } from "./paper_land.mjs";

const sha = (s) => crypto.createHash("sha256").update(s).digest("hex");
const root = fs.mkdtempSync(path.join(os.tmpdir(), "evidence-fixture-"));
const study = path.join(root, "study"), field = path.join(study, "fields", "f", "x"), tree = path.join(root, "tree");
const w = (p, text) => { fs.mkdirSync(path.dirname(p), { recursive: true }); fs.writeFileSync(p, text); return sha(text); };

w(path.join(study, "format", "study.schema.json"), "{}");
const files = [];
// the tree: four reports, plans, one report the store never read
const exps = {
  a: { report: "c/A_RESULTS.md", plan: "c/A_STAKE.md" },   // the strong one
  b: { report: "c/B_RESULTS.md", plan: "c/B_STAKE.md" },   // its report will go missing
  c: { report: "c/C_RESULTS.md", plan: "c/C_STAKE.md" },   // its plan will change
  d: { report: "c/D_RESULTS.md", plan: "c/D_STAKE.md" },   // disputed
  e: { report: "c/E_RESULTS.md", plan: "c/E_STAKE.md" },   // agrees with a, nothing else
};
for (const [k, e] of Object.entries(exps)) {
  e.reportDigest = w(path.join(tree, e.report), `report ${k}\nline two says 1.5\n`);
  e.planDigest = w(path.join(tree, e.plan), `plan ${k}\n`);
  files.push({ at: e.plan, commit: "f".repeat(40), digest: "sha-256:" + e.planDigest, kind: "plan", repo: "R/T" });
  files.push({ at: e.report, commit: "f".repeat(40), digest: "sha-256:" + e.reportDigest, kind: "report", repo: "R/T" });
  const ex = { spec: "ciris/study-experiment/0", id: `exp.${k}`, report: e.report, report_sha256: e.reportDigest, read_at: "f".repeat(40),
    expected: [{ plan: e.plan, sha256: e.planDigest, before_the_report: true }], rerun: { missing: "it has not been run again here" } };
  const text = JSON.stringify(ex);
  e.expDigest = w(path.join(field, "store", "experiments", `exp.${k}.json`), text);
  files.push({ path: `experiments/exp.${k}.json`, digest: "sha-256:" + e.expDigest, kind: "experiment" });
}
w(path.join(tree, "c/NEW_RESULTS.md"), "a report nobody harvested\n");

const recs = [];
const statement = (k, says, extra = {}) => recs.push({
  spec: "ciris/study/0", type: "statement", id: `exp.${k}.s1`, author: "t", held: "reported", kind: "fact", strength: "measured",
  found: "2026-12-01", harvested: "2026-12-17", says, about: { what: "model", name: "x" }, when: "fixture",
  grounds: [{ role: "run", ref: { file: { alg: "sha-256", value: exps[k].expDigest } } },
    { role: "source", ref: { place: { repo: "R/T", commit: "f".repeat(40), path: exps[k].report, at: "line 2" } } }], ...extra });
statement("a", "A holds.");
statement("b", "B holds.");
statement("c", "C holds.");
statement("d", "D holds.");
statement("e", "E holds.", { kind: "conclusion", strength: "open" });
const comparison = (k, match, sealed = "before") => recs.push({ spec: "ciris/study/0", type: "comparison", id: `exp.${k}.s1.vs.r`, author: "t",
  statement: { record: `exp.${k}.s1` }, stake: { file: { alg: "sha-256", value: exps[k].planDigest }, at: exps[k].plan }, clause: `rule ${k}`, expected: `${k} as staked.`,
  chance: { missing: "none" }, sealed, sealed_by: [], runs: { planned: 1, finished: 1 }, state: "scored", match, effect: "found", verdict: "x" });
comparison("a", "met"); comparison("b", "met"); comparison("c", "met"); comparison("d", "met"); comparison("e", "missed");
recs.push({ spec: "ciris/study/0", type: "link", id: "l1", author: "t", from: { record: "exp.e.s1" }, relation: "supports", to: { record: "exp.a.s1" }, because: "E agrees with A." });
recs.push({ spec: "ciris/study/0", type: "link", id: "l2", author: "t", from: { record: "exp.e.s1" }, relation: "corrects", to: { record: "exp.c.s1" }, because: "E puts C right." });
for (const k of Object.keys(exps)) recs.push({ spec: "ciris/study/0", type: "use", id: `u.${k}`, author: "t", statement: { record: `exp.${k}.s1` },
  task: `R GANTT.md T1: do the thing.`, method: { missing: "none" }, role: k === "a" ? "background" : "premise", why: "it bears" });
for (const r of recs) w(path.join(field, "store", "records", r.id + ".json"), JSON.stringify(r));
w(path.join(field, "store", "files.jsonl"), files.map((f) => JSON.stringify(f)).join("\n") + "\n");
w(path.join(field, "store", "rows.jsonl"), "");
w(path.join(field, "store", "waiting.jsonl"), "");
w(path.join(field, "traced.tsv"), "experiment\tline\tnumber\thow\treach\tfile\tat\tas\tplaces\tchance\tshares\nexp.a\t2\t1.5\tsame\tnamed\tc/a.txt\tline 1\t1.5\t1\t0.0\t\nexp.d\t2\t1.5\tnot found\t\t\t\t\t\t\t\n");
w(path.join(field, "questions.json"), JSON.stringify({ questions: { T1: { words: "do the thing", group: "M1", needs: [] }, T2: { words: "the other thing", group: "M1", needs: ["T1"] } }, groups: { M1: { adds: ["T1", "T2"], words: "the first" } } }));
w(path.join(field, "source.json"), JSON.stringify({ report: ["_RESULTS\\.md$"], leave: [] }));
w(path.join(study, "runs", "disputed.tsv"), "source\ttie\tfirst_made_as\tobjection\nexp.d\texp.d | exp.d.s1 | rule d\t{\"match\": \"met\"}\tthe result does not show it\n");
const config = { task_pattern: "GANTT\\.md ([A-Z]\\d+):", questions: "questions.json", focus: { group: "M1", words: "the first" },
  disputed: [{ record: "comparison", path: "runs/disputed.tsv", tie: ["experiment", "statement", "clause"] }], luck: 0.05 };

// then: B's report goes missing, C's plan changes
fs.rmSync(path.join(tree, exps.b.report));
fs.writeFileSync(path.join(tree, exps.c.plan), "plan c, amended later\n");
const m = build({ store: field, tree, config });
const ch = m.chains;

test("a resolved chain: grounds match, numbers in a kept file, agreed by another experiment, met sealed before", () => {
  const a = ch["exp.a.s1"];
  assert.deepEqual(a.grounds.map((g) => g.state), ["match", "match"]);
  assert.ok(a.evidence.every((e) => e.state === "match"));
  assert.equal(a.keys.digestsMatch, true);
  assert.equal(a.keys.numbersKept, true);
  assert.equal(a.keys.agreedByOther, true);
  assert.equal(a.keys.metBefore, true);
  assert.equal(a.experiment, "exp.a");
  assert.match(a.stands, /^stands/);
});

test("a missing evidence file is flagged", () => {
  const b = ch["exp.b.s1"];
  assert.equal(b.grounds.find((g) => g.role === "source").state, "missing");
  assert.equal(b.keys.digestsMatch, false);
  assert.ok(b.against.some((x) => /missing/.test(x)));
});

test("a changed evidence file is a digest mismatch and is flagged", () => {
  const c = ch["exp.c.s1"];
  const plan = c.evidence.find((e) => e.path === exps.c.plan);
  assert.equal(plan.state, "changed");
  assert.equal(c.keys.digestsMatch, false);
  assert.ok(c.against.some((x) => x.includes("differs in the tree today")));
  assert.equal(m.counts.fileCheck.changed, 1);
  assert.equal(m.counts.fileCheck.missing, 1);
});

test("a corrects link speaks against the statement it points at, beside it", () => {
  const c = ch["exp.c.s1"];
  assert.equal(c.keys.notCorrected, false);
  assert.ok(c.against.some((x) => x.startsWith("exp.e.s1 corrects this")));
  assert.equal(ch["exp.e.s1"].keys.notCorrected, true);
});

test("a disputed comparison waits for a person and is shown", () => {
  const d = ch["exp.d.s1"];
  assert.equal(d.keys.notWaiting, false);
  assert.equal(d.disputed.length, 1);
  assert.match(keyWords(d), /WAITS for a person/);
  assert.ok(renderHtml(m).includes("Objection: the result does not show it"));
});

test("a harvested statement is never shown as a prediction, and met is shown as at most", () => {
  for (const c of Object.values(ch)) assert.match(c.timing, /^harvested 2026-12-17, after the result of 2026-12-01: not a prediction$/);
  const text = renderText(m, { all: true });
  assert.doesNotMatch(text.replace(/not a prediction|none is a prediction/g, ""), /prediction/i);
  assert.match(text, /met 4 at most/);
  assert.match(renderText(m, { task: "T1" }), /Result: met \(at most\)/);
});

test("the ordering rule, task by task", () => {
  const t1 = m.sections[0].tasks.find((t) => t.id === "T1");
  // a: nothing waiting, not corrected, measured, met before, agreed, numbers kept, digests match (tie background)
  // b: met before, no agreement; c: corrected; d: waiting; e: open
  assert.deepEqual(t1.chains.map((x) => x.chain.id), ["exp.a.s1", "exp.b.s1", "exp.e.s1", "exp.c.s1", "exp.d.s1"]);
  assert.match(m.orderText, /lexicographically/);
  const t2 = m.sections[0].tasks.find((t) => t.id === "T2");
  assert.equal(t2.chains.length, 0);
  assert.match(renderText(m, {}), /Nothing tied to it on record\./);
  assert.equal(t1.rules.missed, 1);
  assert.equal(t1.rules.met, 4);
});

test("a report the store never read is listed as not harvested yet, with no chain", () => {
  assert.deepEqual(m.notHarvested.map((x) => x.path), ["c/NEW_RESULTS.md"]);
  assert.ok(!Object.values(ch).some((c) => c.report && c.report.startsWith("c/NEW_RESULTS.md")));
});

test("the page makes no external request", () => {
  const html = renderHtml(m);
  assert.doesNotMatch(html, /(src|href)=["']?(https?:)?\/\//i);
  assert.doesNotMatch(html, /@import|url\(/i);
});

// ------------------------------------------------------------------ the graph, with a forward store

const fwdRepo = path.join(root, "fwd"), forward = path.join(fwdRepo, "study", "forward");
const g = (...a) => execFileSync("git", ["-C", fwdRepo, "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", ...a], { encoding: "utf8" }).trim();
fs.mkdirSync(fwdRepo, { recursive: true });
g("init", "-q");
const st = (id, says, grounds) => ({ spec: "ciris/study/0", type: "statement", id, author: "t", held: "asserted", kind: "fact", strength: "measured",
  found: "2026-12-18", says, about: { what: "model", name: "x" }, when: "fixture", grounds });
const rec = (id) => ({ role: "rests_on", ref: { record: id } });
const fx = [
  st("fx.f1", "F1 holds.", [{ role: "run", ref: { file: { alg: "sha-256", value: exps.a.reportDigest }, at: `R/T ${"f".repeat(40)} ${exps.a.report}` } },
    { role: "proof", ref: { place: { repo: "R/T", commit: "f".repeat(40), path: "lean/P/Spine.lean", at: "step_one, line 3" } } }]),
  st("fx.f2", "F2 holds, on F1.", [rec("fx.f1")]),
  st("fx.f3", "F3 holds, on F2.", [rec("fx.f2")]),
  st("fx.f4", "F4 holds, on F3 and on a record no store holds.", [rec("fx.f3"), rec("fx.ghost")]),
  st("fx.lone", "Tied to nothing.", []),
  { spec: "ciris/study/0", type: "use", id: "fx.u1", author: "t", statement: { record: "fx.f1" }, task: "R GANTT.md T1a: the forward thing.", method: { missing: "none" }, role: "premise", why: "w" },
  { spec: "ciris/study/0", type: "use", id: "fx.u4", author: "t", statement: { record: "fx.f4" }, task: "T1a", method: { missing: "none" }, role: "test", why: "w" },
  { spec: "ciris/study/0", type: "link", id: "fx.l1", author: "t", from: { record: "fx.f2" }, relation: "supports", to: { record: "exp.a.s1" }, because: "b" },
  { spec: "ciris/study/0", type: "comparison", id: "fx.f1.vs.r", author: "t", statement: { record: "fx.f1" }, stake: { file: { alg: "sha-256", value: exps.a.planDigest }, at: `${exps.a.plan} at ${"f".repeat(8)}` },
    clause: "rule f", expected: "F1.", chance: { missing: "none" }, sealed: "before", sealed_by: [], runs: { planned: 1, finished: 1 }, state: "scored", match: "met" },
];
for (const r of fx) w(path.join(forward, "fx", "records", r.id + ".json"), JSON.stringify(r, null, 1));
// the same older record copied into two experiments' cited/ folders
const older = fs.readFileSync(path.join(field, "store", "records", "exp.a.s1.json"));
w(path.join(forward, "fx", "cited", "exp.a.s1.json"), older);
w(path.join(forward, "fy", "cited", "exp.a.s1.json"), older);
g("add", "."); g("commit", "-q", "-m", "fx");
const c1 = g("rev-parse", "HEAD");
w(path.join(forward, "fy", "records", "fy.g1.json"), JSON.stringify(st("fy.g1", "G1 holds, on F4.", [rec("fx.f4")])));
g("add", "."); g("commit", "-q", "-m", "fy");
const gconfig = { ...config, task_pattern: "(?:^|GANTT(?:\\.md)?\\s+)([A-Z]\\d+[a-z]?)\\b" };
const G = load({ store: field, tree, config: gconfig, forward });
const ix = G.ix;
const screen = (lines) => { assert.ok(lines.length <= 50, `${lines.length} lines`); return lines.join("\n"); };

test("graph: a cited/ copy of a record a store holds is counted once", () => {
  assert.equal(G.m.forward.cited.copies, 2);
  assert.equal(G.m.forward.cited.heldByAStore, 2);
  assert.equal(G.m.forward.cited.onlyAsCopy, 0);
  assert.equal(G.m.counts.statements, 5 + 6);
  assert.equal(G.E.filter((e) => e.kind === "comparison" && e.from === "exp.a.s1").length, 1);
  const c = counts(G.m, G.E);
  assert.equal(c.forward.nodes.record + 0 >= 6, true);
  assert.equal(c.x.edges.use, 5);
  assert.equal(c.forward.edges.use, 2);
});

test("graph: graph.jsonl holds one line per edge with from, to, kind, role, source", () => {
  const f = path.join(forward, "graph.jsonl");
  writeGraph(f, G.E);
  const lines = fs.readFileSync(f, "utf8").trim().split("\n").map((l) => JSON.parse(l));
  assert.equal(lines.length, G.E.length);
  for (const l of lines) assert.deepEqual(Object.keys(l), ["from", "to", "kind", "role", "source"]);
  const kinds = new Set(lines.map((l) => l.kind));
  for (const k of ["use", "link", "rests_on", "proof", "run", "source", "comparison", "experiment", "file"]) assert.ok(kinds.has(k), k);
  assert.ok(lines.some((l) => l.kind === "proof" && l.to === "theorem:Spine.step_one"));
  assert.ok(lines.some((l) => l.kind === "use" && l.to === "task:T1a" && l.role === "premise" && l.source === "fx.u1"));
  fs.rmSync(f);
});

test("--task: statements by role, comparisons, against, waiting, experiments", () => {
  const q = qTask(ix, "T1a");
  assert.deepEqual(q.roles, { premise: ["fx.f1"], test: ["fx.f4"] });
  assert.equal(q.comparisons.length, 1);
  assert.deepEqual(Object.keys(q.experiments), ["fx"]);
  const t = screen(tTask(ix, q));
  assert.match(t, /met \(at most\)/);
  assert.match(t, /not a finding/);
  const t1 = qTask(ix, "T1");
  assert.deepEqual(t1.roles.premise, ["exp.b.s1", "exp.e.s1", "exp.c.s1", "exp.d.s1"]); // strongest first
  assert.equal(t1.waiting.length, 1);
  assert.ok(t1.against.length >= 3);
  screen(tTask(ix, t1));
});

test("--record: rests on and rested on by, to any depth; links; tasks", () => {
  const q = qRecord(ix, "fx.f2");
  assert.deepEqual(q.restsOn.map((x) => [x.id, x.depth]), [["fx.f1", 1]]);
  assert.deepEqual(q.restedOnBy.map((x) => [x.id, x.depth]), [["fx.f3", 1], ["fx.f4", 2], ["fy.g1", 3]]);
  assert.deepEqual(q.links.map((l) => l.words), ["this supports exp.a.s1"]);
  const f4 = qRecord(ix, "fx.f4");
  assert.deepEqual(f4.restsOn.map((x) => [x.id, x.depth, x.held]), [["fx.f3", 1, true], ["fx.ghost", 1, false], ["fx.f2", 2, true], ["fx.f1", 3, true]]);
  assert.deepEqual(f4.tasks, ["T1a (test)"]);
  screen(tRecord(ix, f4));
});

test("--file and --digest: every record that names it, and whether its bytes match", () => {
  const q = qFile(ix, { file: exps.a.report });
  const d = q.digests.find((x) => x.digest === exps.a.reportDigest);
  assert.equal(d.bytes, "match");
  assert.deepEqual(d.namedBy.map((x) => x.record), ["fx.f1"]);
  assert.deepEqual(q.reports.map((r) => [r.experiment, r.bytes]), [["exp.a", "match"]]);
  assert.ok(q.places.some((p) => p.record === "exp.a.s1"));
  const changed = qFile(ix, { digest: exps.c.planDigest });
  assert.equal(changed.digests[0].bytes, "changed");
  screen(tFile(ix, q));
});

test("--theorem: every record that grounds on a Lean theorem or a place", () => {
  for (const name of ["Spine.step_one", "Spine", "lean/P/Spine.lean"]) assert.deepEqual(qTheorem(ix, name).records.map((r) => r.record), ["fx.f1"], name);
  assert.equal(qTheorem(ix, "Other.x").records.length, 0);
  screen(tTheorem(ix, qTheorem(ix, "Spine.step_one")));
});

test("--falls: the rests_on closure, depth three and more, with the tasks it serves", () => {
  const q = qFalls(ix, "fx.f1");
  assert.deepEqual(q.needsAnotherLook.map((x) => [x.id, x.depth]), [["fx.f2", 1], ["fx.f3", 2], ["fx.f4", 3], ["fy.g1", 4]]);
  assert.deepEqual(Object.keys(q.tasks), ["T1a"]);
  assert.deepEqual(q.tasks.T1a.sort(), ["fx.f1", "fx.f4"]);
  assert.ok(q.attached.some((a) => a.record === "fx.l1"));
  const t = screen(tFalls(ix, q));
  assert.match(t, /need another look/);
  assert.equal(qFalls(ix, "fx.f4").needsAnotherLook.length, 1);
});

test("--orphans: statements tied to no task, tasks with no statement, rests_on to a record no store holds", () => {
  const q = qOrphans(ix, ["T1", "T1a", "T2"]);
  assert.deepEqual(q.statementsWithNoTask.sort(), ["fx.f2", "fx.f3", "fx.lone", "fy.g1"]);
  assert.deepEqual(q.tasksWithNoStatement, ["T2"]);
  assert.deepEqual(q.restsOnMissing.map((x) => [x.record, x.names]), [["fx.f4", "fx.ghost"]]);
  screen(tOrphans(ix, q));
});

test("--since: what was added since a commit or a date", () => {
  const dirs = [{ tag: "forward", dir: forward }];
  const q = qSince(ix, c1, dirs);
  assert.deepEqual(q.records.map((r) => r.record), ["fy.g1"]);
  assert.equal(q.edges, 2); // its rests_on and its experiment
  const all = qSince(ix, "2000-01-01", dirs);
  assert.equal(all.records.length, fx.length + 1); // no cited copy counted
  assert.equal(qSince(ix, "nonsense", dirs).notes.length, 1);
  screen(tSince(ix, q));
});

test("no edge of the graph says a record stands or ranks a task", () => {
  for (const e of G.E) assert.doesNotMatch(`${e.kind} ${e.role}`, /stands|falls|true|rank|score/i);
});

// ------------------------------------------------------------------ the short chain

const shortTree = path.join(root, "short");
w(path.join(shortTree, "doc", "SHORT.md"), [
  "# Short", "", "The chain in three links. Its hypotheses are named, the rows (`Spine.Rows`).", "",
  "**1. One cell a frame.**", "`Spine.step_one`. **proved**", "",
  "**2. The rows are read.**", "`Spine.rows_read`, `other_name`. **read**", "Owed: a second read (X-RUN-2).", "",
  "**3. A step nothing touches.**", "`Spine.lonely_step`. **proved**", "",
  "## Owed", "", "- one thing", "",
].join("\n"));
w(path.join(shortTree, "lean", "P", "Spine.lean"), [
  "namespace P", "structure Rows where", "  x : ℝ", "  x_value : x = 1", "  bar_value : x < 2", "",
  "theorem step_one : True := trivial", "",
  "theorem chain (rows : Spine.Rows) :", "    -- 1. one cell", "    True ∧", "    -- 2. rows", "    (rows.x = 1 ∧ True) := by",
  "  refine ⟨step_one, rows_read rows⟩", "end P", ""].join("\n"));
w(path.join(shortTree, "doc", "AUDIT.md"), "| # | hypothesis | class | evidence |\n|---|---|---|---|\n| N1 | `x_value` | run, gate met | `A_RESULTS.md:2` |\n");
w(path.join(forward, "eval.json"), JSON.stringify([
  { line: 1, claim: "One cell a frame.", class: "derived, checked", evidence: "Spine.step_one", steelman_calls_it: "proved" },
  { line: 2, claim: "One cell a frame is light.", class: "theory", evidence: "step_one does not say light", steelman_calls_it: "proved" }]));
const sconfig = { ...gconfig, short_chain: { page: "doc/SHORT.md", lean: "lean/P/Spine.lean", theorem: "chain", entry_points: [], audit: "doc/AUDIT.md", evaluation: "eval.json", gantt: "GANTT.md" } };
const V = buildShort({ tree: shortTree, ix, config: sconfig, forward });

test("--short: the page's steps in its own order, the theorem's conclusions, binders and Prop fields", () => {
  assert.deepEqual(V.steps.map((s) => [s.n, s.word]), [[1, "proved"], [2, "read"], [3, "proved"]]);
  assert.equal(V.counts.conclusions, 2);
  assert.equal(V.counts.proofTerms, 2);
  assert.deepEqual(V.counts.theoremBinders, ["rows : Spine.Rows"]);
  assert.deepEqual(V.hypotheses.map((h) => h.name), ["x_value", "bar_value"]);
  assert.deepEqual(V.steps[1].lean.uses, ["rows"]);
  assert.deepEqual(V.hypotheses[0].audit.classes, ["run"]);
  assert.equal(V.hypotheses[1].audit.rows.length, 0);
  const text = renderShort(V);
  assert.ok(text.length <= 60, `${text.length} lines`);
  assert.match(text.join("\n"), /Owed: |page owes: a second read/);
});

test("--short: a step with nothing on record says so", () => {
  const s3 = V.steps.find((s) => s.n === 3);
  assert.equal(s3.graph.statements, 0);
  assert.ok(s3.disagree.noConclusion);
  const t = renderShort(V).join("\n");
  assert.match(t, /3\. A step nothing touches\.\n[^\n]*no conclusion in the theorem[\s\S]*?Graph:\s+nothing on record/);
  assert.match(t, /the theorem's link|no conclusion in the theorem/);
  // and the step a record grounds on shows it
  assert.equal(V.steps[0].graph.statements, 1);
});

test("--short: a count mismatch between page and theorem is printed with both counts", () => {
  assert.ok(V.mismatch.includes("the page states 3 steps; the theorem marks 2 links"));
  assert.ok(!V.mismatch.some((x) => /names the hypotheses/.test(x)));
  assert.match(renderShort(V).join("\n"), /PAGE AND THEOREM DIFFER: the page states 3 steps; the theorem marks 2 links\./);
  assert.deepEqual(V.steps[1].disagree.notInTheorem.map((n) => n.split(".").pop()), ["other_name"]);
});

test("--short: two sources' classes that disagree are both shown", () => {
  assert.deepEqual(V.steps[0].evaluation.classes, { "derived, checked": 1, theory: 1 });
  const t = renderShort(V).join("\n");
  assert.match(t, /Evaluation: derived, checked 1, theory 1/);
  assert.match(t, /page "proved", evaluation also theory/);
  assert.deepEqual(V.foot.checked, []);
  assert.match(renderStep(V, 1, G.m).join("\n"), /\[theory\]: One cell a frame is light/);
});

test("--short: a tree with no page says so", () => {
  const v = buildShort({ tree: path.join(root, "tree"), ix, config: sconfig, forward });
  assert.match(renderShort(v)[0], /^No short chain/);
});

// ------------------------------------------------------------------ the path to a milestone

const planText = (extra = "") => [
  "# Plan", "", "| Milestone | Total | Tasks added at this milestone | Evidence required |", "|---|---:|---|---|",
  "| M1 · First | 2 | C1, C2 | the first. |", "| M2 · Second | 4 | D1–D3 | the second. M2 takes the part D2b. |", "",
  "**Common read = C1 → D1.** Shared.", "",
  "**Startable now:** C1 and D2a; under way, D3. Under way ahead of a prerequisite: D2b before D2a.", "",
  "| Tasks | Requires | Deliverable |", "|---|---|---|",
  "| C1 | — | Start. |", "| C2 | C1 | Second. |",
  "| D2a, D2b | —; D2a | A part with its own requirement, and one after it. |",
  "| D1 | C2, D2 | Needs both parts of D2. |",
  "| D3 | Common read | Through the common read. **Part done:** something. |",
  ...extra.split("\n").filter(Boolean), ""].join("\n");

test("--path: layers, the critical chain, milestones, and a lettered part with its own requirement", () => {
  const ptree = path.join(root, "plan1"); w(path.join(ptree, "GANTT.md"), planText());
  const v = buildPath({ tree: ptree, ix, config: { path: { plan: "GANTT.md", target: "M2" } }, forward: null });
  assert.deepEqual(v.layersOut.map((l) => l.tasks), [["C1", "D2a"], ["C2", "D2b"], ["D1"], ["D3"]]);
  assert.equal(v.layers, 4);
  assert.deepEqual(v.critical.map((t) => t.id).slice(-2), ["D1", "D3"]);
  assert.equal(v.chainsOfMaxLength, 2); // C1 → C2 → D1 → D3 and D2a → D2b → D1 → D3
  assert.deepEqual(v.milestones.map((m) => [m.id, m.layer]), [["M1", 2], ["M2", 4]]);
  assert.deepEqual(v.all.find((t) => t.id === "D2b").requires, ["D2a"]);
  assert.deepEqual(v.all.find((t) => t.id === "D1").requires, ["C2", "D2a", "D2b"]);
  assert.deepEqual(v.startable.computed, ["C1", "D2a"]);
  assert.deepEqual(v.startable.plan, ["C1", "D2a"]);
  assert.deepEqual(v.ahead.computed, ["D3"]);
  assert.deepEqual(v.ahead.plan, ["D2b"]);
  assert.deepEqual(v.warnings, []);
  assert.equal(v.commonRead.check.notInTable.length, 0);
  const t = renderPath(v);
  assert.ok(t.length <= 50);
  assert.match(t.join("\n"), /4 LAYERS/);
});

test("--path: a cycle and a missing id are warned about", () => {
  const P = buildPlan(parsePlan(planText("| E1 | E2, G9 | One way. |\n| E2 | E1 | The other way. |")));
  assert.ok(P.warnings.some((x) => /E1 requires G9, which has no row/.test(x)));
  const L = planLayers(P, ["E1"]);
  assert.equal(L.cycles.length, 1);
  assert.match(L.cycles[0], /E1 → E2 → E1|E2 → E1 → E2/);
});

test("--picture: one self-contained SVG, a node per task, x by layer, milestone rules, the longest chain heavy", () => {
  const ptree = path.join(root, "plan2"); w(path.join(ptree, "GANTT.md"), planText());
  const v = buildPath({ tree: ptree, ix, config: { path: { plan: "GANTT.md", target: "M2" } }, forward: null });
  const claims = { items: [{ line: 7, claim: "a", class: "derived", verdict: "covered", tasks: ["D1"] }, { line: 8, claim: "b", class: "theory", verdict: "covered", tasks: ["D1", "C1"] }, { line: 9, claim: "c", class: "owed", verdict: "missing", tasks: [] }] };
  for (const c of [null, claims]) {
    const { svg } = picture(v, { claims: c });
    assert.doesNotMatch(svg, /<script|href=|https?:\/\/(?!www\.w3\.org\/2000\/svg)/);
    for (const id of ["C1", "C2", "D1", "D2a", "D2b", "D3"]) assert.match(svg, new RegExp(`>${id}</text>`));
    assert.equal((svg.match(/stroke="#7a3e9d"/g) || []).length, 2 + 1); // M1, M2 and the legend
    assert.ok((svg.match(/stroke-width="3.6"/g) || []).length >= 3 + 1);
    const x = (id) => Number(svg.match(new RegExp(`<rect x="([0-9.]+)"[^>]*/>\\n<text[^>]*>${id}</text>`))[1]);
    assert.ok(x("C1") < x("C2") && x("C2") < x("D1") && x("D1") < x("D3") && x("D2a") === x("C1"));
  }
  const { svg } = picture(v, { claims });
  assert.match(svg, /2 claims \(covered\) → D1/);
  assert.match(svg, /MISSING: no task covers these \(1\)/);
});

const fakeModel = (records) => {
  const rec = new Map(records.map((r) => [r.id, { spec: "ciris/study/0", ...r }]));
  const m = {};
  Object.defineProperty(m, "_g", { enumerable: false, value: { rec, exps: new Map(), fileByDigest: new Map(), expOf: (s) => ({ id: s._experiment || null }) } });
  return m;
};
const stmt = (id, o = {}) => ({ type: "statement", id, says: o.says || id, about: { what: o.what || "model", name: o.name || id }, when: o.when || id, strength: "measured", grounds: o.run ? [{ role: "run", ref: { file: { alg: "sha-256", value: o.run } } }] : [], numbers: o.numbers, _experiment: o.exp, found: o.found || "2026-12-01" });
const lnk = (from, relation, to) => ({ type: "link", id: `${from}.${relation}.${to}`, from: { record: from }, relation, to: { record: to }, because: "fixture" });

test("--clusters: exact by a repeats link and by one number in one run; a supports link and wording never merge", () => {
  const C = buildClusters(fakeModel([
    stmt("a1", { run: "aa", exp: "e.price1", numbers: [{ name: "price", value: "0.0205139", unit: "per coupling" }] }),
    stmt("a2", { run: "aa", exp: "e.price1", numbers: [{ name: "the price", value: "0.0205139", unit: "per coupling" }] }),
    stmt("a3", { run: "bb", exp: "e.price2", numbers: [{ name: "price", value: "0.0205139", unit: "per coupling" }] }), // another run: not exact
    stmt("a4", { run: "aa", exp: "e.price1", numbers: [{ name: "bar", value: "0.000006667", unit: "1" }] }),
    stmt("a5", { run: "aa", exp: "e.price1", numbers: [{ name: "bar", value: "0.0000006667", unit: "1" }] }), // other magnitude
    stmt("b1", { says: "the same words" }), stmt("b2", { says: "the same words" }),
    stmt("c1"), stmt("c2"), stmt("c3"),
    lnk("c2", "repeats", "c1"), lnk("c3", "supports", "c1"),
  ]), {});
  const of = (id) => C.exact.find((c) => c.ids.includes(id));
  assert.deepEqual(of("a1").ids, ["a1", "a2"]);
  assert.match(of("a1").how.join(), /same number/);
  assert.equal(of("a3").members, 1);
  assert.notEqual(of("a4"), of("a5"));
  assert.notEqual(of("b1"), of("b2"));
  assert.deepEqual(of("c1").ids, ["c1", "c2"]);
  assert.equal(of("c3").members, 1);
  assert.equal(C.links.length, 1);
  assert.equal(C.links[0].relation, "same_evidence");
  assert.notEqual(numberKey("0.000006667"), numberKey("0.0000006667"));
});

test("--clusters near: one claim under other conditions, with its spread and a disagreeing member kept", () => {
  const C = buildClusters(fakeModel([
    stmt("p1", { exp: "e.price1", name: "the band price on the beat", when: "N = 128, amendment 1", numbers: [{ name: "price", value: "0.02051" }] }),
    stmt("p2", { exp: "e.price2", name: "the band price on the beat", when: "N = 160, second pass", numbers: [{ name: "price", value: "0.020512" }] }),
    stmt("p3", { exp: "e.price3", name: "other", numbers: [{ name: "price", value: "0.02060" }] }),
    stmt("q1", { name: "plants" }), stmt("q2", { name: "plants" }),
    stmt("r1"), stmt("r2"), lnk("r2", "supports", "r1"),
    { type: "comparison", id: "p1.vs.x", statement: { record: "p1" }, sealed: "before", match: "met", clause: "x" },
    { type: "comparison", id: "p3.vs.y", statement: { record: "p3" }, sealed: "before", match: "missed", clause: "y" },
    stmt("steelman.l5.claim"), stmt("u1", { exp: "e.alpha1", numbers: [{ name: "gap", value: "1.5" }] }), stmt("u2", { exp: "e.beta1", numbers: [{ name: "width", value: "2.5" }] }),
    lnk("u1", "supports", "steelman.l5.claim"), lnk("u2", "supports", "steelman.l5.claim"),
  ]), { generic_names: ["plants"], claim_prefix: "steelman." });
  assert.notEqual(C.near.find((c) => c.ids.includes("u1")), C.near.find((c) => c.ids.includes("u2"))); // no chaining through a claim
  assert.equal(C.near.find((c) => c.ids.includes("steelman.l5.claim")).members, 1);
  const of = (id) => C.near.find((c) => c.ids.includes(id));
  assert.deepEqual(of("p1").ids, ["p1", "p2", "p3"]);
  assert.deepEqual(of("p1").conditions.grid, ["N = 128", "N = 160"]);
  assert.ok(of("p1").disagree.some((d) => /1 met and 1 missed/.test(d)));
  assert.equal(of("p1").canonical, "p1");
  assert.notEqual(of("q1"), of("q2"));
  assert.notEqual(of("r1"), of("r2")); // a supports link is an edge, not a join
  assert.ok(of("r2").edges.includes("supports → r1"));
  assert.ok(of("p1").how.includes("the same campaign family and quantity name"));
});

test("--requires-overrides: proposed edges beside the table, labelled, with what could not apply", () => {
  const ptree = path.join(root, "plan3"); w(path.join(ptree, "GANTT.md"), planText());
  const ov = { source: "AUDIT.md", nodes: [{ id: "C2a", requires: ["C1"] }], changes: [
    { why: "D1 needs only C2a", narrow: { from: "C2", to: "C2a", for: ["D1"] } },
    { why: "D2b stands alone", remove: [["D2a", "D2b"]] },
    { why: "no such edge", remove: [["D3", "C1"]] }] };
  const v = buildPath({ tree: ptree, ix, config: { path: { plan: "GANTT.md", target: "M2" } }, forward: null, overrides: ov });
  assert.equal(v.proposal.treeLayers, 4);
  assert.equal(v.layers, 4); // C1 → C2a → D1 → D3 holds the length
  assert.deepEqual(v.all.find((t) => t.id === "D1").requires, ["C2a", "D2a", "D2b"]);
  assert.deepEqual(v.all.find((t) => t.id === "D2b").requires, []);
  assert.deepEqual(v.proposal.removed, [["C2", "D1"], ["D2a", "D2b"]]);
  assert.equal(v.proposal.failed.length, 1);
  assert.match(renderPath(v).join("\n"), /A PROPOSAL, NOT THE TREE'S PLAN/);
  assert.match(picture(v, {}).svg, /an edge the proposal adds/);
});

test("legs: the five weights follow the printed rules", () => {
  const D = (o) => ({ claim: { class: o.cls, against: o.against || [] }, proof: { theorems: o.thms || [], ruled: [] }, evidence: o.ev || [], derivations: o.der || 0, waits: o.waits || 0 });
  const thm = (inputs = []) => ({ theorem: "F.t", at: "lean/F.lean:3", corollaries: ["G.lean:9 x (restates it)"], inputs });
  const ev = (exps, cmps, against = []) => ({ record: "r", near: { experiments: exps, how: [], conditions: {}, disagree: [] }, comparisons: cmps, against });
  const met = { sealed: "before", match: "met" };
  assert.equal(weighLeg(D({ cls: "derived, checked", thms: [thm()] })).colour, "thick green");
  assert.equal(weighLeg(D({ cls: "derived, checked", thms: [thm([{ kind: "ruled", type: "Ruled" }])] })).colour, "medium green");
  assert.equal(weighLeg(D({ cls: "derived, checked", thms: [thm()], ev: [ev(["e1", "e2"], [met])] })).colour, "medium green");
  assert.equal(weighLeg(D({ cls: "derived, checked", thms: [thm()], ev: [ev(["e1"], [met])] })).colour, "amber");
  assert.equal(weighLeg(D({ cls: "derived, checked", thms: [thm()], ev: [ev(["e1", "e2"], [met, { sealed: "after", match: "met" }])] })).colour, "amber");
  assert.equal(weighLeg(D({ cls: "derived, checked", thms: [thm([{ kind: "measured", type: "Rows" }])] })).colour, "amber");
  assert.equal(weighLeg(D({ cls: "measured", ev: [ev(["e1"], [met])], against: ["x contradicts r"] })).colour, "amber, against");
  assert.equal(weighLeg(D({ cls: "owed", der: 1 })).colour, "red");
  assert.equal(weighLeg(D({ cls: "measured, tentative" })).colour, "red");
  assert.equal(weighLeg(D({ cls: "theory" })).colour, "grey");
  assert.equal(weighLeg(D({ cls: "derived, checked", thms: [thm()], ev: [ev(["e1", "e2", "e3"], [met])] })).width, 3);
});

test("legs: what is tied to a claim counts, against links count against, background adds nothing", () => {
  const ltree = path.join(root, "leantree"); w(path.join(ltree, "lean/CIRISHolon/Keep.lean"), "theorem kb_lt_one (lam : Real) : lam < 1 := sorry\n");
  const thm = { type: "statement", id: "t.thm", says: "kb < 1", about: { what: "model", name: "Keep.kb_lt_one" }, when: "x", strength: "proved", grounds: [{ role: "proof", ref: { place: { repo: "r", commit: "c", path: "lean/CIRISHolon/Keep.lean", at: "kb_lt_one, line 1" } } }] };
  const runS = stmt("t.run", { run: "aa", exp: "e.one1" });
  const doc = { type: "statement", id: "t.doc", says: "a note", about: { what: "record", name: "n" }, when: "x", strength: "reported", grounds: [{ role: "source", ref: { place: { repo: "r", commit: "c", path: "NOTE.md", at: "line 3" } } }] };
  const bg = stmt("t.bg");
  const claim = { type: "statement", id: "steelman.l9.c", says: "the leak is below one", about: { what: "model", name: "c" }, when: "x", strength: "measured", grounds: [] };
  const m = fakeModel([claim, thm, runS, doc, bg,
    { ...lnk("t.thm", "supports", "steelman.l9.c"), native: "re-tie 1 of W.md, for the leg steelman.l9.c" },
    lnk("steelman.l9.c", "tests", "t.run"), lnk("t.doc", "supports", "steelman.l9.c"), lnk("t.q", "qualifies", "steelman.l9.c"),
    { type: "use", id: "weak.reties.r1.use.f3a.bg", statement: { record: "t.bg" }, task: "GANTT.md F3a: x", role: "background", why: "context" }]);
  m._g.rec.set("t.q", { type: "statement", id: "t.q", says: "q", about: { what: "x", name: "q" }, when: "x", grounds: [] });
  const C = buildClusters(m, {});
  const reties = new Map([["steelman.l9.c", [m._g.rec.get("weak.reties.r1.use.f3a.bg")]]]);
  const T = tiesOf({ claim: "steelman.l9.c", tasks: ["F3a"], C, m, tree: ltree, cfg: { lean_dir: "lean/CIRISHolon" }, reties });
  assert.deepEqual(T.theorems.map((t) => [t.theorem, t.at]), [["Keep.kb_lt_one", "lean/CIRISHolon/Keep.lean:1"]]);
  assert.deepEqual(T.records.map((r) => r.record), ["t.run"]);
  assert.deepEqual(T.derivations, ["NOTE.md"]);
  assert.equal(T.against.length, 1);
  assert.equal(T.background, 1);
  const D = { claim: { class: "derived, unchecked", against: [] }, proof: { theorems: [], ruled: [] }, evidence: [], derivations: 0, waits: 0 };
  assert.equal(weighLeg({ ...D, ties: T }).colour, "amber, against");
  assert.equal(weighLeg({ ...D, ties: { ...T, against: [] } }).colour, "thick green");
  assert.equal(weighLeg(D).colour, "red");
  assert.match(weighLeg({ ...D, ties: T }).has.ties.theorems + "", /1/);
});

test("--task: a task with no claim shows its forward plan by level, planned not run, and the lessons its stake registers", () => {
  const ttree = path.join(root, "tasktree");
  w(path.join(ttree, "conformance/x/LOCAL_STATE_STAKE.md"), "# Local state stake\n\n## LESSONS REGISTERED\n\n| M-LONE-READ-FOR-A-JOINT | ... |\n| M-READER-LEFT-OUT | ... |\n\nJudged not to apply: M-PLANT-SECTOR (no plant).\n\n## Gates\n");
  w(path.join(ttree, "lean/CIRISHolon/Loc.lean"), "theorem fixed (x : Nat) : x = x := rfl\n");
  const place = (p, at = "line 1") => ({ place: { repo: "r", commit: "c", path: p, at } });
  const E = "found.a9a.local_state";
  const recs = [
    { type: "statement", id: `${E}.goal`, kind: "question", says: "What fixes the local state?", about: { what: "model", name: "q" }, when: "x", strength: "open", grounds: [{ role: "source", ref: place("conformance/x/LOCAL_STATE_STAKE.md") }], _experiment: E },
    { type: "statement", id: `${E}.choice1`, kind: "choice", says: "L = 6", about: { what: "method", name: "c" }, when: "x", grounds: [{ role: "source", ref: place("conformance/x/LOCAL_STATE_STAKE.md") }], _experiment: E },
    { type: "statement", id: `${E}.thm`, kind: "proof", says: "fixed", about: { what: "model", name: "Loc.fixed" }, when: "x", strength: "proved", grounds: [{ role: "proof", ref: place("lean/CIRISHolon/Loc.lean", "fixed, line 1") }], _experiment: E },
    { type: "statement", id: "old.s1", kind: "fact", says: "an old run", about: { what: "model", name: "o" }, when: "x", strength: "measured", grounds: [{ role: "run", ref: { file: { alg: "sha-256", value: "ab" } } }] },
    { type: "use", id: `${E}.use1`, statement: { record: "old.s1" }, task: "CIRISHolon GANTT.md A9a: fix the local state", role: "premise", why: "x", _experiment: E },
    { type: "comparison", id: "old.s1.vs.r", statement: { record: "old.s1" }, sealed: "before", match: "met", clause: "r" },
  ];
  const m = fakeModel(recs);
  for (const r of recs) if (r._experiment) m._g.rec.get(r.id)._experiment = r._experiment;
  const q = buildTask({ m, t: "A9a", tree: ttree, config: { clusters: { lean_dir: "lean/CIRISHolon" } } });
  assert.equal(q.statements, 4);
  assert.equal(q.viaExperiment, 3);
  assert.deepEqual(q.level.claim.map((x) => x.id), [`${E}.goal`]);
  assert.equal(q.level.proof[0].theorems[0].at, "lean/CIRISHolon/Loc.lean:1");
  assert.equal(q.level.evidence[0].comparisons[0].match, "met");
  assert.equal(q.experiments[0].state, "planned, not run");
  assert.deepEqual(q.experiments[0].lessons.ids, ["M-LONE-READ-FOR-A-JOINT", "M-READER-LEFT-OUT"]);
  assert.deepEqual(q.experiments[0].lessons.notApplying, ["M-PLANT-SECTOR"]);
  const t = renderTask(q).join("\n");
  assert.match(t, /no steelman claim is tied/);
  assert.match(t, /planned, not run/);
  assert.match(t, /lessons the stake names \(registry rows, read from the tree\): 2/);
  assert.match(t, /M-LONE-READ-FOR-A-JOINT: named in the stake, no discharge beside it; reviewers: no objection on record/);
});

test("legs: proved and identified is strong; a pure identification stays grey", () => {
  const D = (o) => ({ claim: { class: o.cls, against: o.against || [] }, proof: { theorems: o.thms || [], ruled: [] }, evidence: [], derivations: 0, waits: 0 });
  const thm = (inputs = []) => ({ theorem: "StraightLine.step1", at: "lean/S.lean:3", corollaries: [], inputs });
  const a = weighLeg(D({ cls: "theory", thms: [thm()] }));
  assert.equal(a.colour, "thick green"); assert.equal(a.identified, true);
  assert.equal(weighLeg(D({ cls: "theory" })).colour, "grey");
  assert.equal(weighLeg(D({ cls: "theory", thms: [thm([{ kind: "ruled", type: "Ruled" }])] })).colour, "grey");
  assert.equal(weighLeg(D({ cls: "derived, checked", thms: [thm()] })).identified, false);
});

const PAGE2 = ["# End to end, short", "", "## 1. Proved, with no input (`chain_core`)", "", "1. A pattern moves one cell (`Step1`, `StraightLine.step1`). **proved**",
  "2. The beat has 36 wells (`ConeCount.count_36`). **proved**", "", "## 2. Identified", "", "| field | the reading | what would test it | GANTT |", "|---|---|---|---|",
  "| `topSpeedIsLight` | one cell a frame is light | the common cone | B13, B16 (M4) |", "| `sixteenIsGeneration` | the sixteen are a generation | the sectors | A10, A12 |", "",
  "## 3. Read (`chain_measured`)", "", "**The walk takes the third pattern.** **read** (`NuThirdRead.takes_with`)", "", "## 4. Ruled", "", "- **`8 pi` as the share:** `Ruled.actAngle`. **ruled**", ""].join("\n");

test("--chain2: the page by its groups, identifications matched to legs, links with no leg and green legs with no link", () => {
  const P = parsePage2(PAGE2);
  assert.deepEqual(P.proved.map((l) => [l.n, l.theorems]), [[1, ["Step1", "StraightLine.step1"]], [2, ["ConeCount.count_36"]]]);
  assert.deepEqual(P.identified.map((r) => [r.field, r.tasks]), [["topSpeedIsLight", ["B13", "B16"]], ["sixteenIsGeneration", ["A10", "A12"]]]);
  assert.equal(P.read[0].theorems[0], "NuThirdRead.takes_with");
  assert.equal(P.ruled.length, 1);
  assert.equal(identificationOf(P, { claim: "steelman.l67.top_speed_is_light", tasks: ["B14"] }).field, "topSpeedIsLight");
  assert.equal(identificationOf(P, { claim: "steelman.l23.one_generation", tasks: ["A12"] }).field, "sixteenIsGeneration");
  const W = { legs: [
    { claim: "steelman.l67.top_speed_is_light", colour: "thick green", identified: true, tasks: ["B14"], theorems: ["StraightLine.step1"] },
    { claim: "steelman.l9.other", colour: "thick green", identified: false, tasks: ["A1"], theorems: ["Other.thing"] }] };
  const R = compareChain({ page: "P.md", lean: null, ...P }, W);
  assert.deepEqual(R.links[0].legs.map((g) => g.claim), ["steelman.l67.top_speed_is_light"]);
  assert.ok(R.noLeg.some((x) => /36 wells/.test(x)));
  assert.deepEqual(R.greenNoLink.map((g) => g.claim), ["steelman.l9.other"]);
});

test("labels: cut at a word with an ellipsis, marks dropped, a fallback for empty text, held under a width", () => {
  assert.equal(cutWords("The **walk** takes the `third` pattern that moves with the read", 8), "The walk takes the third pattern that moves…");
  assert.equal(cutWords("short and plain", 8), "short and plain");
  assert.equal(cutWords("Prove the quantitative cone theorem: `", 8), "Prove the quantitative cone theorem");
  assert.equal(cutWords("", 8, "", "the fallback name"), "the fallback name");
  assert.equal(cutWords("Derive the encounter, at every occupancy", 3), "Derive the encounter…");
  const f = fitWords("Derive the encounter rule at every occupancy of the lattice", 6, 24);
  assert.ok(f.length <= 24 && f.endsWith("…") && !/\s…$/.test(f));
  assert.ok(!fitWords("one two three", 6, 40).endsWith("…"));
});

// every element that uses a strength hue carries data-s; no other element does
const ragLeaks = (svg) => { const hues = [...Object.values(RAG), ...Object.values(RAG_TINT)].map((h) => h.toLowerCase()); return (svg.match(/<[^>]+>/g) || []).filter((tag) => hues.some((h) => tag.toLowerCase().includes(h)) && !/data-s="[GPAR]"/.test(tag)); };

test("pictures: red, amber and green are used for strength marks only, each doubled by a letter", () => {
  const ptree = path.join(root, "plan4"); w(path.join(ptree, "GANTT.md"), planText());
  const v = buildPath({ tree: ptree, ix, config: { path: { plan: "GANTT.md", target: "M2" } }, forward: null });
  const W = { legs: [
    { claim: "steelman.l1.a", says: "A proved thing about the walk and its beat", colour: "thick green", identified: true, tasks: ["D1"], theorems: ["F.t"], tied: [], against: [] },
    { claim: "steelman.l2.b", says: "A thin thing", colour: "amber, against", tasks: ["D1"], theorems: [], tied: [{ id: "r.x" }], against: ["x qualifies y"] },
    { claim: "steelman.l3.c", says: "An owed thing", colour: "red", tasks: ["D1"], theorems: [], tied: [], against: [] },
    { claim: "steelman.l4.d", says: "A reading", colour: "grey", tasks: ["D1"], theorems: [], tied: [], against: [] }] };
  const m = fakeModel([]);
  const B = buildBrief({ m, v, W, t: "D1", tree: ptree, config: {} });
  assert.deepEqual(B.legs.map((l) => l.rag), ["G", "A", "R", "grey"]);
  assert.deepEqual(B.standsOn.direct.map((b) => b.id), ["C2", "D2a", "D2b"]);
  assert.deepEqual(B.standsOn.further.map((b) => b.id), ["C1"]);
  assert.ok(B.legs.every((l) => l.label && !/^steelman\./.test(l.label)));
  const { svg } = taskPicture(B, { drawn: "fixture" });
  assert.deepEqual(ragLeaks(svg), []);
  for (const L of ["G", "A", "R"]) assert.match(svg, new RegExp(`data-s="${L}"[^>]*>(?:<[^>]+>)*?<text[^>]*>${L}</text>|>${L}</text>`));
  assert.match(svg, />KEY</);
  assert.match(svg, /G green: proved, or proved and identified/);
  assert.ok(!/font-size="(1[0-5]|[0-9])"/.test(svg)); // nothing below 16 px
  const lane = lanePicture(v, v.lanes.length ? v.lanes[0].name : "x", laneOf(v), { drawn: "fixture" });
  if (!lane.missing) assert.deepEqual(ragLeaks(lane.svg), []);
  const over = picture(v, { claims: { legs: true, rules: [["thick green", "x"], ["amber", "y"], ["red", "z"], ["grey", "w"]], items: W.legs.map((l) => ({ line: 1, claim: l.claim, class: "c", verdict: l.colour, tasks: l.tasks, identified: l.identified, width: 1 })), counts: {}, provedIdentified: 1 } }).svg;
  assert.deepEqual(ragLeaks(over), []);
  assert.match(renderBrief(B).join("\n"), /TO REQUEST/);
  const lm = laneOf(v), byTask = new Map([["D1", W.legs]]);
  const big = bigPicture(v, lm, byTask, "D1", { drawn: "fixture" }).svg;
  assert.deepEqual(ragLeaks(big), []);
  assert.match(big, /you are here: D1/);
  assert.match(big, />KEY</);
  assert.ok(!/font-size="(1[0-5]|[0-9])"/.test(big));
  assert.match(whereLine(v, lm, "D3"), /layer 4 of 4/);
  assert.match(whereLine(v, lm, "D3"), /position 4 of 4 on the critical chain/);
});

test("--chain2: the Lean file maps each conjunct's Prop to the theorems its proof term cites, and each identification to its citations", () => {
  const lean = ["def CoreProp : Prop :=", "    -- 1. the top speed", "    Step1 ∧", "    (∀ r : Fin 3, A.pos r = A.pos r) ∧", "    Step3", "",
    "theorem chain_core : CoreProp := by", "  unfold CoreProp", "  have gg := Grp.link_gauge", "  exact ⟨step1_one_cell_per_frame, fun r => (CubeWalk.frame_in_cell r).2.2, ⟨gg.1, step3_thirds⟩⟩", "",
    "structure Identifications where", "  /-- The top speed (`Step1`, `OffsetWalk.speed_bound`) is light. Tested by the cone (GANTT B13, B16). -/", "  topSpeedIsLight : Prop",
    "  /-- The reader is one (STEELMAN line 75). Tested by HAND-9 (GANTT B2). -/", "  readerIsForced : Prop", ""].join("\n");
  const L = parseLean2(lean);
  assert.equal(L.conjuncts.length, 3);
  assert.deepEqual(L.conjuncts[0].proof, ["step1_one_cell_per_frame"]);
  assert.deepEqual(L.conjuncts[1].proof, ["CubeWalk.frame_in_cell"]);
  assert.deepEqual(L.conjuncts[2].proof, ["Grp.link_gauge", "step3_thirds"]);
  assert.deepEqual(L.ids.map((x) => [x.field, x.theorems, x.line]), [["topSpeedIsLight", ["step1_one_cell_per_frame", "OffsetWalk.speed_bound"], null], ["readerIsForced", [], 75]]);
  const page = { leanParse: {}, identified: [{ field: "topSpeedIsLight", theorems: L.ids[0].theorems }, { field: "readerIsForced", theorems: [], line: 75 }] };
  assert.equal(identificationOf(page, { claim: "steelman.l235.x", line: 235, tasks: [], theorems: ["StraightLine.step1_one_cell_per_frame"] }).field, "topSpeedIsLight");
  assert.equal(identificationOf(page, { claim: "steelman.l75.y", line: 75, tasks: [], theorems: [] }).field, "readerIsForced");
  assert.equal(identificationOf(page, { claim: "steelman.l9.top_speed_is_light", line: 9, tasks: [], theorems: [] }), null);
});

test("labels: a theorem leads with what it concludes, keeps its short name, and a long label is cut at a clause", () => {
  assert.equal(conclusionLabel("For 0 <= lam <= 1 and every momentum k, the compounded leak is below one.", "CIRISHolon.CompoundKeep.Kb_lt_one"), "The compounded leak is below one (for 0 <= lam <= 1 and every momentum k) [CompoundKeep.Kb_lt_one]");
  assert.equal(conclusionLabel("On the compounded carrier, for 0 <= lam <= 1, the keep is at most one.", "CompoundKeep.keep_le_one"), "The keep is at most one (on the compounded carrier, for 0 <= lam <= 1) [CompoundKeep.keep_le_one]");
  assert.match(conclusionLabel("Taking dLo, dHi and dOne as the literal values: 0.94645 < lamStar < 0.94646, all by norm_num.", "EndToEnd.diff_hand_numbers"), /^0\.94645 < lamStar < 0\.94646.*\[EndToEnd\.diff_hand_numbers\]$/);
  assert.match(conclusionLabel("All by norm_num.", "X.y"), /^X\.y: its record says only/);
  assert.equal(conclusionLabel("The beat has 36 wells.", "ConeCount.count_36"), "The beat has 36 wells. [ConeCount.count_36]");
  const long = "The walk takes the third pattern that moves with the read at every strength from 0.0057 to 0.6242, which holds a frame's third of the bit, on one frame repeated with a fresh reader";
  const c = cutClause(long, 110);
  assert.ok(c.length <= 111 && c.endsWith("…"));
  assert.ok(/(0\.6242|bit)…$/.test(c));
});

test("--task: a theorem resolves from its place by name in at, then by line, then by record id; a link's missing end is named", () => {
  const lt = path.join(root, "lt2"); w(path.join(lt, "lean/CIRISHolon/Ripples.lean"), "import X\n\n/-- doc -/\ntheorem pauli_cap (w : Nat) :\n  w = w := rfl\n\ntheorem other : True := trivial\n");
  const lx = leanIndex(lt, { lean_dir: "lean/CIRISHolon" });
  assert.equal(resolveTheorem({ path: "lean/CIRISHolon/Ripples.lean", at: "line 4, theorem pauli_cap, through line 5" }, lt, lx).at, "lean/CIRISHolon/Ripples.lean:4");
  const byLine = resolveTheorem({ path: "lean/CIRISHolon/Ripples.lean", at: "line 5" }, lt, lx);
  assert.equal(byLine.theorem, "Ripples.pauli_cap"); assert.equal(byLine.by, "line number");
  assert.equal(resolveTheorem({ path: "lean/CIRISHolon/Ripples.lean", at: "somewhere" }, lt, lx, "x.proof.other").at, "lean/CIRISHolon/Ripples.lean:7");
  const none = resolveTheorem({ path: "lean/CIRISHolon/Gone.lean", at: "line 9" }, lt, lx, "x.proof.gone");
  assert.equal(none.at, null); assert.equal(none.tried.length, 2);
  assert.equal(refLabel({ record: "a.b" }, new Map()), "a.b (not in the stores loaded)");
  assert.equal(refLabel({ place: { path: "conformance/gravity/MISFITS.md", at: "line 98" } }, new Map()), "conformance/gravity/MISFITS.md (line 98)");
});

test("--task: lessons by content under any heading; the relational three answered or not", () => {
  const lt = path.join(root, "lt3");
  w(path.join(lt, "conformance/gravity/MISFITS.md"), "| id | lesson | from |\n|---|---|---|\n| **M-LONE-READ-FOR-A-JOINT** | one alone | X |\n| **M-READER-LEFT-OUT** | reader | Y |\n| **M-JOINT-NOT-MEASURED** | joint | Z |\n| **M-SPINE-UNREAD** | spine | W |\n");
  w(path.join(lt, "STAKE.md"), "# Stake\n\n## 2. Edges\n\nM-SPINE-UNREAD is why we read the spine.\n\n## 11. Lessons\n\n| M-LONE-READ-FOR-A-JOINT | gate G3 stakes the set |\n| M-READER-LEFT-OUT | named only |\n| M-NOT-A-ROW | x |\n");
  const reg = misfitRegistry(lt, {});
  const L = lessonsOf(path.join(lt, "STAKE.md"), null, reg);
  assert.deepEqual(L.groups.map((g) => [g.heading, g.ids]), [["2. Edges", ["M-SPINE-UNREAD"]], ["11. Lessons", ["M-LONE-READ-FOR-A-JOINT", "M-READER-LEFT-OUT"]]]);
  assert.deepEqual(L.relational.map((r) => [r.id, r.answered, r.named]), [["M-LONE-READ-FOR-A-JOINT", true, true], ["M-READER-LEFT-OUT", false, true], ["M-JOINT-NOT-MEASURED", false, false]]);
});

test("lean views: lint for cases that ignore the case, hypotheses beside citations, standing, misfits, theorems in prose", () => {
  const lt = path.join(root, "lt4");
  w(path.join(lt, "lean/CIRISHolon/Reader.lean"), ["def ReaderBits : Stat → Type", "  | .labelled => PUnit", "  | .fermi => PUnit", "  | .bose => PUnit", "",
    "def Good : Stat → Nat", "  | .labelled => 1", "  | .fermi => 2", "", "theorem cap (ι : Type) (w d : ι → Nat) (hd : ∀ a, d a ≤ 1) : w = w := rfl", "", "theorem bad : True := sorry", ""].join("\n"));
  w(path.join(lt, "lean/CIRISHolon.lean"), "import CIRISHolon.Reader\n");
  w(path.join(lt, "conformance/gravity/MISFITS.md"), "| id | lesson | from |\n|---|---|---|\n| **M-READER-LEFT-OUT** | the reader left out | X |\n");
  w(path.join(lt, "conformance/x/A_STAKE.md"), "# A stake\n\nM-READER-LEFT-OUT: gate G4 reads the reader. Uses Reader.cap for fermi.\n");
  const L = leanLint(lt, "Reader");
  assert.deepEqual(L.warnings.map((x) => [x.def, x.arms]), [["ReaderBits", 3]]);
  const m = fakeModel([{ type: "statement", id: "p.u1", kind: "choice", says: "U1 takes Reader.cap to force fermi statistics.", about: { what: "method", name: "u1" }, when: "x", grounds: [] },
    { type: "statement", id: "p.l1", kind: "lesson", says: "M-READER-LEFT-OUT again", about: { what: "x", name: "l" }, when: "x", grounds: [] }]);
  const H = hypothesesView({ m, tree: lt, name: "cap", cfg: { lean_dir: "lean/CIRISHolon" } });
  assert.equal(H.statement, "w = w");
  assert.deepEqual(H.binders.map((b) => [b.names, b.prop]), [["ι", false], ["w d", false], ["hd", true]]);
  assert.deepEqual(H.cites.map((c) => c.id), ["p.u1"]);
  assert.equal(H.stakes.length, 1);
  const S = leanStanding({ tree: lt, target: "Reader", cacheFile: path.join(lt, "cache.json") });
  assert.equal(S.imported, true); assert.equal(S.sorry, 1); assert.equal(S.built, null);
  const M = misfitView({ m, tree: lt, id: "M-READER-LEFT-OUT", cfg: {} });
  assert.equal(M.row.lesson, "the reader left out");
  assert.deepEqual(M.stakes.map((x) => [x.stake, x.against]), [["conformance/x/A_STAKE.md", ["G4"]]]);
  assert.deepEqual(M.records.map((r) => r.id), ["p.l1"]);
  assert.deepEqual(proseTheorems(m, lt, { lean_dir: "lean/CIRISHolon" }).idx.get("Reader.cap"), ["p.u1"]);
});

test("--task: the relational three as the stake names them and as the reviewers' records find them; a later plan supersedes", () => {
  const tt = path.join(root, "tt5");
  w(path.join(tt, "S1_STAKE.md"), "# S1\n\n## 11. Lessons\n\n| M-READER-LEFT-OUT | gate G5 reads the reader |\n");
  w(path.join(tt, "S2_STAKE.md"), "# S2\n\nnothing\n");
  const place = (p) => ({ place: { repo: "r", commit: "c", path: p, at: "line 1" } });
  const mk = (E, stake, extra = []) => [
    { type: "statement", id: `${E}.c`, kind: "choice", says: "The reader is typed. M-READER-LEFT-OUT is not discharged: the type is empty.", about: { what: "m", name: "c" }, when: "x", found: E.endsWith("_2") ? "2026-12-19" : "2026-12-18", grounds: [{ role: "source", ref: place(stake) }], _experiment: E },
    { type: "use", id: `${E}.u`, statement: { record: "old.s" }, task: "GANTT.md A9a: x", role: "premise", why: "x", _experiment: E }, ...extra];
  const vac = { type: "statement", id: "found.a9a.local_state_2.v", kind: "fact", says: "The gate answering M-JOINT-NOT-MEASURED is vacuous: it reads one reader.", about: { what: "m", name: "v" }, when: "x", grounds: [], _experiment: "found.a9a.local_state_2" };
  const recs = [...mk("found.a9a.local_state", "S1_STAKE.md"), ...mk("found.a9a.local_state_2", "S2_STAKE.md", [vac]), { type: "statement", id: "old.s", says: "old", about: { what: "m", name: "o" }, when: "x", grounds: [] }];
  const m = fakeModel(recs);
  for (const r of recs) if (r._experiment) m._g.rec.get(r.id)._experiment = r._experiment;
  const q = buildTask({ m, t: "A9a", tree: tt, config: {} });
  assert.deepEqual(q.experiments.map((e) => [e.id, e.supersededBy || null]), [["found.a9a.local_state_2", null], ["found.a9a.local_state", "found.a9a.local_state_2"]]);
  const t = renderTask(q).join("\n");
  assert.match(t, /M-READER-LEFT-OUT: named in the stake, with a discharge; reviewers: not discharged \(1 record/);
  assert.match(t, /M-JOINT-NOT-MEASURED: not named; reviewers: vacuous \(1 record: found\.a9a\.local_state_2\.v\)/);
  assert.doesNotMatch(t, /M-JOINT-NOT-MEASURED: not named; reviewers: not discharged/);
  assert.doesNotMatch(t, /answered/);
});

test("goals: the ledger table by code reproduces Study's M1 line at fd430a56", () => {
  let text = null;
  try { text = xfs("git", ["-C", path.resolve(path.dirname(new URL(import.meta.url).pathname), "../.."), "show", "fd430a56:papers/CLAIMS.tsv"], { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }); } catch { text = null; }
  const fixture = ["# ledger", "id\tsource\tanchor\tclaim\tkind\tlean\tstatus\tnote\tfinding",
    "a\tpapers/I.md:1\tx\tc\tderived\tA.b\tPROVED\t-\t-", "b\tpapers/I.md:2\tx\tc\tderived\t-\tABSENT\t-\t-", "c\tpapers/III.md:3\tx\tc\trun\tconformance/X.md\tRUN\t-\t-", "d\tSTEELMAN.md:4\tx\tc\tderived\tA.c\tPROVED\t-\t-"].join("\n");
  const f = parseLedger(fixture);
  assert.deepEqual(tally(f.filter((r) => ["I", "II", "III"].includes(r.paper))), { rows: 3, PROVED: 1, NARROWER: 0, RUN: 1, ABSENT: 1, OWED: 0 });
  if (text) assert.deepEqual(tally(parseLedger(text).filter((r) => ["I", "II", "III"].includes(r.paper))), { rows: 28, PROVED: 21, NARROWER: 0, RUN: 1, ABSENT: 6, OWED: 0 });
});

test("goals: a per-result requirement starts on what exists; its later part sits where its words put it; no signed goal", () => {
  const gt = path.join(root, "goaltree");
  const plan = ["# Plan", "", "| Milestone | Total | Tasks added at this milestone | Evidence required |", "|---|---:|---|---|",
    "| M1 · Foundations | 2 | C1, C2 | [I](papers/I.md): audit the proofs. |", "| M2 · Interacting | 3 | D1 | [IV](papers/IV.md): derive. |", "",
    "| Lane | Count | Start independently | Handoffs |", "|---|---|---|---|", "| One | 3 | C1 | C1 → D1 |", "",
    "| Tasks | Requires | Deliverable |", "|---|---|---|",
    "| C1 | Per result; for M2, D1 | Audit each result. |", "| C2 | — | Second check. |", "| D1 | — | Derive. |", ""].join("\n");
  w(path.join(gt, "GANTT.md"), plan);
  w(path.join(gt, "engine/MISSION.md"), "# Mission\n\n## Mission inheritance\n\nCIRISHolon serves CIRIS Meta-Goal M-1: sustainable adaptive coherence.\n\n- **Autonomy:** no hidden engine.\n- **Justice:** compute by declared error.\n\n## Structural refusals\n\n- not a renderer;\n- not a benchmark.\n");
  w(path.join(gt, "papers/CLAIMS.tsv"), "id\tsource\tanchor\tclaim\tkind\tlean\tstatus\tnote\tfinding\na\tpapers/I.md:1\tx\tc\tderived\t-\tPROVED\t-\t-\n");
  const v = buildPath({ tree: gt, ix, config: { path: { plan: "GANTT.md", target: "M2" } }, forward: null });
  assert.equal(v.all.find((t) => t.id === "C1").layer, 1);
  assert.deepEqual(v.all.find((t) => t.id === "C1·M2").requires, ["D1"]);
  const G = buildGoals({ tree: gt, forward: null, v, W: null, config: { path: { plan: "GANTT.md" } }, legsByTask: null });
  assert.equal(G.mission.statement, "sustainable adaptive coherence.");
  assert.deepEqual(G.mission.commitments.map((c) => c.name), ["Autonomy", "Justice"]);
  assert.equal(G.mission.refusals.length, 2);
  assert.equal(G.milestones[0].ready, true);
  assert.match(G.milestones[0].meet, /C1·M2/);
  const t = renderGoals(G).join("\n");
  assert.match(t, /GOAL, APPROACH, METHOD: none is signed/);
  assert.match(t, /M1 Foundations \[I\]: READY TO GO \(C1, C2\)/);
});

test("goals: readiness prints STARTABLE and TO MEET apart; READY only with its list; a milestone blocked from outside is not ready", () => {
  const gt = path.join(root, "goaltree2");
  const plan = ["# Plan", "", "| Milestone | Total | Tasks added at this milestone | Evidence required |", "|---|---:|---|---|",
    "| M1 · Foundations | 1 | C1 | [I](papers/I.md): audit. |", "| M2 · Interacting | 3 | D1–D3 | [IV](papers/IV.md): derive. |", "| M3 · Charged | 1 | E1 | [V](papers/V.md): identify. |", "",
    "| Tasks | Requires | Deliverable |", "|---|---|---|",
    "| C1 | — | Audit. |", "| D1 | — | First. **Not started.** |", "| D2 | D1 | Second, `|x|` kept in the cell. |", "| D3 | D2 | Third. |", "| E1 | D3 | Charged. |", ""].join("\n");
  w(path.join(gt, "GANTT.md"), plan);
  const v = buildPath({ tree: gt, ix, config: { path: { plan: "GANTT.md", target: "M3" } }, forward: null });
  assert.match(v.all.find((x) => x.id === "D2").title, /`\|x\|` kept in the cell/);
  const G = buildGoals({ tree: gt, forward: null, v, W: null, config: { path: { plan: "GANTT.md" } }, legsByTask: null });
  const [m1, m2, m3] = G.milestones;
  assert.deepEqual([m1.ready, m2.ready, m3.ready], [true, true, false]);
  assert.deepEqual(m2.startable, ["D1"]);            // only its first task: D2 and D3 wait on D1
  assert.deepEqual(m2.remaining, ["D1", "D2", "D3"]);  // nothing in it is started, and the view says so
  assert.deepEqual(m3.startable, []);
  assert.match(m3.why, /E1 needs D3/);
  const t = renderGoals(G).join("\n");
  assert.match(t, /M2 Interacting \[IV\]: READY TO GO \(D1\)/);
  assert.match(t, /STARTABLE: D1\./);
  assert.match(t, /TO MEET: 3 of its 3 tasks not met/);
  assert.match(t, /M3 Charged \[V\]: not ready to go/);
  assert.doesNotMatch(t, /READY(?! TO GO \()/);
});

// a fake CIRISStudy harness: M-1, one mission, two studies (unify, kernel), the page data and its words
function fakeStudy(dir) {
  w(path.join(dir, "harness/studies.json"), JSON.stringify({ meta: { name: "Meta-Goal M-1", says: "Promote coherence.", at: "https://x" },
    missions: [{ id: "holon", name: "CIRISHolon", repo: "R/H", why: "what do two walkers share?", how: "one cell a tick." }],
    studies: [{ id: "h-papers", mission: "holon", field: "nature", asks: "What do the papers claim?", from: ["papers"] },
      { id: "h-unify", mission: "holon", field: "nature", asks: "Does one rule give the masses?", from: ["conformance.unify"] },
      { id: "h-kernel", mission: "holon", field: "nature", asks: "Does the kernel compute what it should?", from: ["engine"] }] }));
  w(path.join(dir, "docs/data/index.json"), JSON.stringify({ built: "2026-12-18T00:00:00+00:00", meta: {}, missions: [{ id: "holon", at: "f".repeat(40) }],
    topics: [{ id: "h-papers", conf: "drawn", reports: ["papers.i"] }, { id: "h-unify", conf: "drawn", reports: ["conformance.unify.a1"] }, { id: "h-kernel", conf: "medium", reports: ["engine.k1"] }],
    studies: [{ id: "papers.i", says: [] , read: true }, { id: "conformance.unify.a1", says: [{ id: "conformance.unify.a1.s1", conf: "medium" }, { id: "conformance.unify.a1.s2", conf: "low" }] }, { id: "engine.k1", says: [{ id: "engine.k1.s1", conf: "medium" }] }] }));
  w(path.join(dir, "harness/conclusions.json"), JSON.stringify({ "h-kernel": { answer: "Yes, on every case tried.", status: "yes" } }));
  w(path.join(dir, "docs/data/history.json"), "{}");
  w(path.join(dir, "docs/app.js"), 'const CONF = { medium: ["medium confidence", "eval"], drawn: ["no answer yet", "unk"], unread: ["not read yet", "unk"] };\n');
  return dir;
}

test("study: Study's M-1, mission and studies are read with its own words; experiments and tasks attach by the printed rule", () => {
  const sd = fakeStudy(path.join(root, "fakestudy"));
  fs.mkdirSync(path.join(sd, "fields/nature/holon"), { recursive: true });
  assert.equal(studyRootOf(path.join(sd, "fields/nature/holon")), sd);
  const S = readStudy(sd, "holon");
  assert.equal(S.meta.says, "Promote coherence.");
  assert.equal(S.mission.why, "what do two walkers share?");
  const u = S.studies.find((x) => x.id === "h-unify"), k = S.studies.find((x) => x.id === "h-kernel");
  assert.equal(u.answer, "The reports have been read. The answer hasn't been drawn yet.");
  assert.equal(u.confWords, "no answer yet");
  assert.deepEqual(u.byConf, { medium: 1, low: 1 });
  assert.equal(k.answer, "Yes, on every case tried.");
  assert.equal(k.confWords, "medium confidence");
  const place = (p) => ({ place: { repo: "r", commit: "c", path: p, at: "line 1" } });
  const recs = [
    { type: "statement", id: "conformance.unify.a1.s1", says: "old", about: { what: "m", name: "o" }, when: "x", grounds: [] },
    { type: "statement", id: "e1.s", says: "x", about: { what: "m", name: "x" }, when: "x", found: "2026-12-19", grounds: [{ role: "source", ref: place("conformance/unify/A_STAKE.md") }, { role: "rests_on", ref: { record: "conformance.unify.a1.s1" } }], _experiment: "e1" },
    { type: "use", id: "e1.u", statement: { record: "e1.s" }, task: "GANTT.md D1: x", role: "premise", why: "x", _experiment: "e1" },
    { type: "statement", id: "e2.s", says: "x", about: { what: "m", name: "x" }, when: "x", grounds: [{ role: "run", ref: { file: { alg: "sha-256", value: "0" }, at: "R/H abc engine/kernel/runs/r.txt" } }], _experiment: "e2" },
    { type: "use", id: "e2.u", statement: { record: "e2.s" }, task: "GANTT.md D2: x", role: "premise", why: "x", _experiment: "e2" },
    { type: "statement", id: "unify.x.s", says: "x", about: { what: "m", name: "x" }, when: "x", grounds: [], _experiment: "unify.x" },
    { type: "statement", id: "misc.s", says: "x", about: { what: "m", name: "x" }, when: "x", grounds: [], _experiment: "misc" }];
  const m = fakeModel(recs);
  for (const r of recs) if (r._experiment) m._g.rec.get(r.id)._experiment = r._experiment;
  const E = attachExperiments(m, S);
  assert.deepEqual(Object.fromEntries(E.map((e) => [e.id, e.study])), { e1: "h-unify", e2: "h-kernel", misc: null, "unify.x": "h-unify" });
  assert.equal(studyOfTask(m, "D1", E, S).id, "h-unify");
  assert.equal(studyOfTask(m, "D2", E, S).id, "h-kernel");
  assert.equal(studyOfTask(m, "D3", E, S, { papersStudy: "h-papers" }).by, "its milestone's paper");
  const H = sinceHarvest(E, { ...S, mission: { ...S.mission, atTime: "2026-12-18T00:00:00Z" } });
  assert.deepEqual(H.experiments.map((x) => x.id), ["e1"]);
  return { S, m };
});

test("why: a brief for a task under each of two studies opens with that study's question; the strip leads both pictures", () => {
  const sd = fakeStudy(path.join(root, "fakestudy2"));
  const gt = path.join(root, "whytree");
  const plan = ["# Plan", "", "| Milestone | Total | Tasks added at this milestone | Evidence required |", "|---|---:|---|---|",
    "| M1 · Foundations | 3 | D1–D3 | [I](papers/I.md): audit the proofs. |", "",
    "| Tasks | Requires | Deliverable |", "|---|---|---|",
    "| D1 | — | Fix the state. Then more words. |", "| D2 | D1 | Check the kernel. |", "| D3 | D2 | Join. |", ""].join("\n");
  w(path.join(gt, "GANTT.md"), plan);
  w(path.join(gt, "conformance/gravity/MISFITS.md"), ["| id | lesson | from |", "|---|---|---|",
    "| **M-LONE-READ-FOR-A-JOINT** | one alone. DISCHARGE: before a freeze, show one thing alone can hold it, or stake the set | x |",
    "| **M-READER-LEFT-OUT** | reader. DISCHARGE: name the reader, kept or fresh | x |",
    "| **M-JOINT-NOT-MEASURED** | joint. DISCHARGE: take three reads and measure the joint; or say so | x |", ""].join("\n"));
  const S = readStudy(sd, "holon");
  const place = (p) => ({ place: { repo: "r", commit: "c", path: p, at: "line 1" } });
  const recs = [
    { type: "statement", id: "e1.s", says: "x", about: { what: "m", name: "x" }, when: "x", grounds: [{ role: "source", ref: place("conformance/unify/A_STAKE.md") }], _experiment: "e1" },
    { type: "use", id: "e1.u", statement: { record: "e1.s" }, task: "GANTT.md D1: x", role: "premise", why: "x", _experiment: "e1" },
    { type: "statement", id: "e2.s", says: "x", about: { what: "m", name: "x" }, when: "x", grounds: [{ role: "source", ref: place("engine/kernel/K_STAKE.md") }], _experiment: "e2" },
    { type: "use", id: "e2.u", statement: { record: "e2.s" }, task: "GANTT.md D2: x", role: "premise", why: "x", _experiment: "e2" }];
  const m = fakeModel(recs);
  for (const r of recs) if (r._experiment) m._g.rec.get(r.id)._experiment = r._experiment;
  const v = buildPath({ tree: gt, ix: null, config: { path: { plan: "GANTT.md", target: "M1" } }, forward: null });
  const config = { path: { plan: "GANTT.md" }, goals: { papers_study: "h-papers" } };
  const G = buildGoals({ tree: gt, forward: null, v, W: null, config, legsByTask: null, m, S });
  const stagesD2 = Object.fromEntries(STAGES.map((k) => [k, { on: k === "prove" || k === "predict", why: [] }]));
  const open = (t) => { const Y = buildWhy({ S, G, v, t, m, exps: G._exps, tree: gt, config, stages: t === "D2" ? stagesD2 : null }); const B = buildBrief({ m, v, W: null, t, tree: gt, config }); B.why = Y; return { Y, B, text: renderBrief(B).join("\n") }; };
  const a = open("D1"), b = open("D2");
  assert.match(a.text.split("\n").slice(0, 5).join("\n"), /^WHY THIS WORK\n  1\. M-1: "Promote coherence\."[^\n]*\n  2\. Mission CIRISHolon[^\n]*\n  3\. Study h-unify: "Does one rule give the masses\?"/);
  assert.match(b.text.split("\n").slice(0, 5).join("\n"), /  3\. Study h-kernel: "Does the kernel compute what it should\?" Study's answer so far: "Yes, on every case tried\."/);
  assert.match(a.text, /  4\. Milestone M1 · Foundations, which it serves, requires: "I: audit the proofs\." \[GANTT\.md:5\]/);
  assert.match(a.text, /  5\. Task D1: "Fix the state\." \[GANTT\.md:9\]/);
  assert.match(a.text, /  6\. Its result lets D2 \(Check the kernel\.\) start; 2 tasks stand behind it in all/);
  assert.match(a.text, /WHAT COUNTS: M-LONE-READ-FOR-A-JOINT: before a freeze, show one thing alone can hold it, or stake the set; M-READER-LEFT-OUT: name the reader, kept or fresh; M-JOINT-NOT-MEASURED: take three reads and measure the joint; and statements on record are taken as generated/);
  assert.ok(a.text.indexOf("WHY THIS WORK") < a.text.indexOf("BRIEF FOR D1"));
  assert.match(b.text, /  7\. WHERE THIS STANDS: define – · derive – · identify – · prove ✓ · predict ✓ · explain – \[/);
  assert.deepEqual(renderGoals(G, { down: "D2", stagesByTask: new Map([["D2", stagesD2]]) }), renderWhy(b.Y));
  // the pictures: the strip at the top, the study's question in it, no red, amber or green, nothing under 16 px
  const tp = taskPicture(b.B, { drawn: "fixture" }).svg;
  const big = bigPicture(v, laneOf(v), new Map(), "D2", { drawn: "fixture", goals: G, why: b.Y }).svg;
  assert.match(tp, /WHERE THIS STANDS <\/tspan>.*prove ✓.*explain –/);
  for (const svg of [tp, big]) {
    assert.match(svg, /WHY THIS WORK/);
    assert.match(svg, /Does the kernel compute what it should\?/);
    assert.match(svg, /WHAT COUNTS/);
    assert.deepEqual(ragLeaks(svg), []);
    assert.ok(!/font-size="(1[0-5]|[0-9])"/.test(svg));
    assert.ok(svg.indexOf("WHY THIS WORK") < svg.indexOf("D2:") || svg.indexOf("WHY THIS WORK") < svg.indexOf("The route"));
  }
});

// a tree for the stage rules: a definition, a checked and an unchecked theorem, a derivation note, a frozen stake, the backpass
function stageTree(dir) {
  w(path.join(dir, "lean/CIRISHolon.lean"), "import CIRISHolon.Checked\n");
  w(path.join(dir, "lean/CIRISHolon/Checked.lean"), "namespace Checked\n\nstructure State where\n  n : Nat\n\ntheorem ok : 1 = 1 := rfl\n\nend Checked\n");
  w(path.join(dir, "lean/CIRISHolon/Loose.lean"), "namespace Loose\n\ntheorem open1 : 1 = 1 := rfl\n\nend Loose\n");
  w(path.join(dir, "conformance/c/WALK_NOTE.md"), "a derivation\n");
  w(path.join(dir, "conformance/c/X_STAKE.md"), "# X stake: does it hold?\n\n**FROZEN 2026-12-10**, committed alone.\n\n## The question\n\nDoes the walk hold its speed?\n\n## Prediction\n\nThe speed is 1 to 1e-9.\n\n## Branches\n\n- B1, hit: the speed is 1 within 1e-9.\n- B2, miss: it is not.\n");
  w(path.join(dir, "conformance/c/Y_STAKE.md"), "# Y stake\n\n**FROZEN 2026-12-11**\n\n## Prediction\n\nY is 2.\n");
  w(path.join(dir, "conformance/c/Y_RESULTS.md"), "read\n");
  w(path.join(dir, "conformance/c/Z_STAKE.md"), "# Z stake (FROZEN 2026-12-12, blind: sealed values)\n\n## Prediction\n\nSECRET 42\n");
  w(path.join(dir, "conformance/c/draft_prefreeze/W_STAKE.md"), "# W (FROZEN 2026-12-01)\n");
  w(path.join(dir, "PHILOLOGY_BACKPASS.md"), "# words\n\n**WALK.** Old English. **KEEP.**\n\n**BEAT, PULSE.** A stroke. **AMEND:** say frames.\n\n**FORCED.** no verdict here.\n");
  return dir;
}

test("stages: each of the six rules, from what is on record; a node can hold several; marks are ticks and dashes", () => {
  const st = stageTree(path.join(root, "stagetree"));
  assert.deepEqual(parseBackpass(fs.readFileSync(path.join(st, "PHILOLOGY_BACKPASS.md"), "utf8")).map((b) => `${b.word}:${b.verdict}`), ["walk:KEEP", "beat:AMEND", "pulse:AMEND"]);
  const place = (p) => ({ place: { repo: "r", commit: "c", path: p, at: "line 1" } });
  const recs = [
    { type: "statement", id: "d.def", kind: "definition", says: "the state", about: { what: "m", name: "x" }, when: "x", grounds: [] },
    { type: "statement", id: "d.doc", kind: "conclusion", says: "derived", about: { what: "m", name: "x" }, when: "x", grounds: [{ role: "source", ref: place("conformance/c/WALK_NOTE.md") }] },
    { type: "statement", id: "p.fact", kind: "fact", says: "ran", about: { what: "m", name: "x" }, when: "x", grounds: [] },
    { type: "comparison", id: "p.fact.vs.b1", statement: { record: "p.fact" }, sealed: "before", match: "met", expected: "1" },
    { type: "comparison", id: "p.fact.vs.b2", statement: { record: "p.fact" }, sealed: "after", match: "missed", expected: "2" }];
  const m = fakeModel(recs);
  const ctx = stageContext({ tree: st, m, cacheFile: path.join(st, "no_cache.json") });
  const at = (n) => stagesOf(n, ctx);
  const only = (S) => STAGES.filter((k) => S[k].on);
  const lx = { get: (n) => ctx.where(n) };
  assert.deepEqual(only(at({ theorems: [{ theorem: "Checked.State", at: lx.get("Checked.State") }] })), ["define"]);
  assert.deepEqual(only(at({ records: [m._g.rec.get("d.def")] })), ["define"]);
  assert.deepEqual(only(at({ records: [{ id: "s", grounds: [{ ref: place("engine/kernel/SPEC_WGSL.md") }] }] })), ["define"]);
  assert.deepEqual(only(at({ theorems: [{ theorem: "Loose.open1", at: lx.get("Loose.open1") }] })), ["derive"]);  // not in the root import list, not built
  assert.deepEqual(only(at({ records: [m._g.rec.get("d.doc")] })), ["derive"]);
  assert.deepEqual(only(at({ legs: [{ claim: "steelman.l1", identified: true }] })), ["identify"]);
  assert.match(at({ legs: [{ claim: "l", identification: { field: "readFirst", test: "the CPT map", owner: "M1" } }] }).identify.why[0], /readFirst; test: the CPT map; owner: M1/);
  assert.deepEqual(only(at({ legs: [{ claim: "l", class: "identification" }] })), ["identify"]);
  const P = at({ theorems: [{ theorem: "Checked.ok", at: lx.get("Checked.ok") }] });
  assert.deepEqual(only(P), ["prove"]); assert.match(P.prove.why[0], /in the root import list/);
  const Q = at({ records: [m._g.rec.get("p.fact")] });
  assert.deepEqual(only(Q), ["predict"]); assert.deepEqual(Q.predict.why, ["p.fact.vs.b1: met"]); // sealed after is no prediction
  assert.deepEqual(only(at({ stakes: ["conformance/c/X_STAKE.md"] })), ["predict"]);
  assert.deepEqual(only(at({ records: [], own: [], stakes: ["conformance/c/WALK_NOTE.md"] })), []); // not frozen
  const E = at({ text: "The walk keeps its beats." });
  assert.deepEqual(only(E), ["explain"]); assert.deepEqual(E.explain.why, ['"walk" KEEP', '"beat" AMEND']);
  assert.deepEqual(only(at({ text: "forced" })), []); // a headword with no verdict does not count
  // several at once, and the marks
  const many = at({ theorems: [{ theorem: "Checked.ok", at: lx.get("Checked.ok") }], records: [m._g.rec.get("d.def")], text: "a walk" });
  assert.equal(marks(many), "define ✓ · derive – · identify – · prove ✓ · predict – · explain ✓");
  // a task's own plans count for predict, older statements tied to it for reading do not
  assert.deepEqual(only(at({ records: [m._g.rec.get("p.fact")], own: [] })), []);
});

test("--predictions: frozen stakes not read, with what they predict and their branches; a blind stake is never opened", () => {
  const st = stageTree(path.join(root, "stagetree2"));
  const P = predictions({ tree: st });
  assert.deepEqual(P.list.map((p) => p.file), ["conformance/c/X_STAKE.md", "conformance/c/Z_STAKE.md"]); // Y is read; W is a pre-freeze copy
  const x = P.list[0];
  assert.equal(x.frozen, "2026-12-10");
  assert.equal(x.question, "Does the walk hold its speed?");
  assert.equal(x.predicts, "The speed is 1 to 1e-9.");
  assert.deepEqual(x.branches, ["B1, hit: the speed is 1 within 1e-9.", "B2, miss: it is not."]);
  const t = renderPredictions(P).join("\n");
  assert.match(t, /Z_STAKE\.md \(frozen 2026-12-12\) SEALED/);
  assert.doesNotMatch(t, /SECRET|42/);
});

test("--predictions: a head saying DRAFT or not frozen is no freeze unless an act of freezing stands; NATURE when the deciding sections name a measurement", () => {
  const st = path.join(root, "predkind");
  w(path.join(st, "conformance/c/N_STAKE.md"), "# N stake: a ratio, frozen before the next measurement\n\nWritten and reviewed.\n\n## The prediction\n\nThe ratio is 33.361.\n\n## The test\n\n- Read: the first result posted on arXiv with 0.5 % precision.\n");
  w(path.join(st, "conformance/c/I_STAKE.md"), "# I stake\n\nFROZEN 2026-12-10.\n\n## Branches\n\n- ONE: the cell is one Planck length within the margin.\n- OFF: it is not; the sphere measurement is reported.\n");
  w(path.join(st, "conformance/c/D_STAKE.md"), "# D stake. DRAFT, not frozen\n\nDRAFT 1. It changes nothing frozen.\n\n## Branches\n\n- K: the PDG value is missed.\n");
  w(path.join(st, "conformance/c/F_STAKE.md"), "# F stake. FROZEN 2026-12-19 under the research lead's standing approval (the text is draft 2)\n\nDRAFT 2. Not frozen. No run has been made.\n\n## Branches\n\n- A: the run proves it.\n");
  w(path.join(st, "conformance/c/T_STAKE.md"), "# T stake\n\n**DRAFT 2026-12-14, revised after one review; frozen on the research lead's standing word of 2026-12-14**\n\n## Outcomes\n\n- HIT: within a factor of a measured ratio.\n");
  const P = predictions({ tree: st });
  assert.deepEqual(P.list.map((p) => `${path.basename(p.file)}:${p.kind}`), ["F_STAKE.md:INSTRUMENT", "I_STAKE.md:INSTRUMENT", "N_STAKE.md:NATURE", "T_STAKE.md:NATURE"]);
  assert.deepEqual(P.drafts.map((d) => path.basename(d.file)), ["D_STAKE.md"]);
  assert.equal(P.list.find((p) => p.file.endsWith("N_STAKE.md")).kindWord, "arXiv");
  const t = renderPredictions(P).join("\n");
  assert.match(t, /NATURE: 2 predictions about nature/);
  assert.match(t, /INSTRUMENT: 2 stakes on the instrument/);
  assert.match(t, /NOT FROZEN: 1 stakes[^\n]*\n  conformance\/c\/D_STAKE\.md: head says "DRAFT"/);
  assert.equal(kindOf(["# x", "## Gates", "- arXiv check"]).kind, "INSTRUMENT"); // a measurement word outside the deciding sections does not count
});

process.on("exit", () => fs.rmSync(root, { recursive: true, force: true }));

// ------------------------------------------------------------------ runs and --milestones
import { readRuns, runsInTree, gateRows, gateTally, stakeFacts, answersOf, renderTaskRuns } from "./runs.mjs";
import { buildMilestones, renderMilestones, chainTo } from "./milestones.mjs";

function runTree(dir, { secondGate = "yes", withInd = false, frozen = true } = {}) {
  w(path.join(dir, "conformance/u/D1_STAKE.md"), [`# D1: a stake. ${frozen ? "FROZEN 2026-12-19" : "Not frozen"}`, "", "```", "task: D1", frozen ? "status: Frozen 2026-12-19" : "status: draft", "rule.MAIN.answers: NOT-DECIDED | PROVED-AS-STATED | PROVED-ADDED (kind named)", "rule.DEPTH.answers (per L): NOT-READ | DEPTH-d (the depth)", "runs: 3", "```", ""].join("\n"));
  w(path.join(dir, "conformance/u/d1_runs/logs/GATES.tsv"), ["gate\tgreen\tnote", "G0\tno\tfirst try", "G0\tyes\trerun", `G1\t${secondGate}\t-`, "G2-CI\tnot run\tgates nothing", "column-K\tnot a gate\t-", ""].join("\n"));
  w(path.join(dir, "conformance/u/D1_RESULTS.md"), ["# D1 results", "", "Stake `D1_STAKE.md`, frozen at `abcdef1234567`. Gates in `d1_runs/logs/GATES.tsv`.", "", "## The result", "",
    "| rule | answer (1 of 3) | expected |", "|---|---|---|", "| MAIN | PROVED-AS-STATED (1 of 3) | PROVED-ADDED |", "", "DEPTH reads DEPTH-15 at L = 12 and DEPTH-17 at L = 18.", "",
    "## Owed", "", "Run 3.", ...(withInd ? ["", "## Corrections after the independent read", "", "none"] : []), ""].join("\n"));
  // a results document whose stake ties no task is not a run of any task
  w(path.join(dir, "conformance/u/OLD_STAKE.md"), "# OLD. FROZEN 2026-01-01\n");
  w(path.join(dir, "conformance/u/OLD_RESULTS.md"), "# old\n\nStake `OLD_STAKE.md`.\n");
  return dir;
}

test("runs: a frozen stake tied to its task, a results document, every gating gate green; last row stands; answers in the stake's words", () => {
  const rows = gateRows("gate\tresult\nG1 a\tRED (x)\nG2\tGREEN\nG1 b\tGREEN after amendment\nG3\tNOT RUN; confirming only\n");
  const T = gateTally(rows);
  assert.deepEqual([T.gating, T.green], [2, 2]);
  // a mid-cell GREEN in a table is not a status; a text line's is
  assert.equal(gateRows("| gate | result |\n|---|---|\n| G1 | (a) 12 of 12 GREEN |\n", { tablesOnly: true }).length, 0);
  assert.equal(gateTally(gateRows("G0  spine   GREEN  ok\nG1  walk    RED  no\nNot run here: G2\n")).green, 1);
  const st = stakeFacts("# A5 with A4a. FROZEN\n```\ntask: A5, A4a\nrule.X.answers: NONE | X-ONE (a) | X-d\n```\n");
  assert.deepEqual(st.tasks, ["A5", "A4a"]);
  assert.deepEqual(answersOf("X reads X-12 and X-14.", st.rules)[0].answer, "X-12, X-14");
  const t1 = runTree(path.join(root, "runs1"));
  const [r] = runsInTree(t1, "main");
  assert.equal(r.run, true);
  assert.deepEqual(r.tasks, ["D1"]);
  assert.equal(r.frozenAt, "abcdef1234567");
  assert.deepEqual([r.gates.green, r.gates.gating], [2, 2]);
  assert.deepEqual(r.answers.map((a) => `${a.rule} ${a.answer}`), ["MAIN PROVED-AS-STATED", "DEPTH DEPTH-15, DEPTH-17"]);
  assert.deepEqual(r.runsMarked, ["1 of 3"]);
  assert.equal(r.independent.length, 0);
  // a red gating gate, or a stake not frozen: not run
  assert.equal(runsInTree(runTree(path.join(root, "runs2"), { secondGate: "no" }), "x")[0].run, false);
  assert.equal(runsInTree(runTree(path.join(root, "runs3"), { frozen: false }), "x")[0].run, false);
});

test("runs: several trees, labelled; the same document in two trees is one entry; an independent read is found", () => {
  const a = runTree(path.join(root, "runsA")), b = runTree(path.join(root, "runsB")), c = runTree(path.join(root, "runsC"), { withInd: true });
  const R = readRuns([{ label: "main", dir: a }, { label: "forward/x", dir: b }]);
  assert.equal(R.byTask.get("D1").length, 1);
  assert.deepEqual(R.byTask.get("D1")[0].trees, ["main", "forward/x"]);
  const R2 = readRuns([{ label: "main", dir: a }, { label: "fwd", dir: c }]);
  assert.equal(R2.byTask.get("D1").length, 2);
  const t = renderTaskRuns("D1", R2, { exit: { at: "GANTT.md:9", text: "First." } }).join("\n");
  assert.match(t, /D1 RUN \[fwd\]: stake conformance\/u\/D1_STAKE\.md, frozen at abcdef12/);
  assert.match(t, /independent read: "Corrections after the independent read"/);
  assert.match(t, /gates: 2 of 2 gating gates green, from conformance\/u\/d1_runs\/logs\/GATES\.tsv/);
  assert.match(t, /exit still owes: the plan row \(GANTT\.md:9\): "First\." \| the stake asks 3 runs; answers marked 1 of 3 \| the results document's headings: Owed/);
});

test("--milestones: a run counts as out of the way for what needs it, never as met; blocked by what; the chain's next three", () => {
  const gt = path.join(root, "goaltree3");
  w(path.join(gt, "GANTT.md"), ["# Plan", "", "| Milestone | Total | Tasks added at this milestone | Evidence required |", "|---|---:|---|---|",
    "| M1 · Foundations | 1 | C1 | [I](papers/I.md): audit. |", "| M2 · Interacting | 3 | D1–D3 | [IV](papers/IV.md): derive. |", "",
    "| Tasks | Requires | Deliverable |", "|---|---|---|", "| C1 | — | Audit. |", "| D1 | — | First. |", "| D2 | D1 | Second. |", "| D3 | D2 | Third. |", ""].join("\n"));
  w(path.join(gt, "papers/CLAIMS.tsv"), "id\tsource\tanchor\tclaim\tkind\tlean\tstatus\tnote\tfinding\na\tpapers/IV.md:1\tx\tc\tderived\t-\tRUN\t-\t-\n");
  runTree(gt);
  const v = buildPath({ tree: gt, ix, config: { path: { plan: "GANTT.md", target: "M2" } }, forward: null });
  const R = readRuns([{ label: "main", dir: gt }]);
  const G = buildGoals({ tree: gt, forward: null, v, W: null, config: { path: { plan: "GANTT.md" } }, legsByTask: null, runs: R });
  assert.deepEqual(G.milestones[1].run, ["D1"]);
  assert.deepEqual(G.milestones[1].startable, ["D2"]);
  assert.deepEqual(G.milestones[1].remaining, ["D1", "D2", "D3"]);
  assert.deepEqual(chainTo(v, "M2"), ["D1", "D2", "D3"]);
  const M = buildMilestones({ G, v });
  const m2 = M.find((x) => x.id === "M2");
  assert.deepEqual([m2.tasks.length, m2.run, m2.met, m2.startable, m2.next], [3, ["D1"], [], ["D2"], ["D2", "D3"]]);
  assert.deepEqual(m2.blocked, [{ id: "D3", by: ["D2"] }]);
  const t = renderMilestones(M, { G, v, trees: [{ label: "main", dir: gt }], planLine: "Plan GANTT.md." }).join("\n");
  assert.match(t, /^M2 \| 3 \| 1 \| 0 \| 1 \| 1 \| 1: 0, 0, 1, 0, 0 \| D2, D3$/m);
  assert.match(t, /blocked \(1\): D3 by D2/);
  assert.match(t, /D1 RUN \[main\]/);
  assert.match(renderGoals(G).join("\n"), /TO MEET: 3 of its 3 tasks not met \(1 of them run: D1; a run is not met\)/);
});

// a run stake with green gates is never shown as not started: the path's standing, startable, the views
import { leanCount, runWords } from "./runs.mjs";
import { loadForwards } from "./chains.mjs";
import { setLeanTrees, leanIndex as leanIndex2 } from "./clusters.mjs";

test("runs: a run with green gates is the task's standing on the path (proved when its lead counts every staked Lean statement), never 'not started'; what needs it starts", () => {
  assert.deepEqual(leanCount("## The result\n\n**Every gate is green; all 31 owed statements are proved as stated in `X.lean`.**\n"), { n: 31, noun: "owed statements", text: "all 31 owed statements are proved as stated" });
  assert.equal(leanCount("## The result\n\n**Every one of the\n35 staked declarations is in the file.**").n, 35);
  assert.equal(leanCount("## The result\n\n**Every staked declaration of the eight rules, 28 in all, is in the file.**").n, 28);
  assert.equal(leanCount("## The result\n\n**K2 reads.**"), null);
  const gt = path.join(root, "goaltree4");
  w(path.join(gt, "GANTT.md"), ["# Plan", "", "| Milestone | Total | Tasks added at this milestone | Evidence required |", "|---|---:|---|---|",
    "| M1 · Interacting | 3 | D1–D3 | [IV](papers/IV.md): derive. |", "",
    "| Tasks | Requires | Deliverable |", "|---|---|---|", "| D1 | — | First. **Not started.** |", "| D2 | D1 | Second. |", "| D3 | D2 | Third. |", ""].join("\n"));
  runTree(gt);
  // the results lead counts the staked Lean statements: proved
  const rf = path.join(gt, "conformance/u/D1_RESULTS.md");
  fs.writeFileSync(rf, fs.readFileSync(rf, "utf8").replace("## The result\n", "## The result\n\n**All 4 staked statements are proved as stated.**\n"));
  const R = readRuns([{ label: "fwd", dir: gt }]);
  assert.equal(R.best("D1").proved, true);
  assert.match(R.words("D1"), /^proved, 4 of 4 staked statements \(frozen stake D1_STAKE\.md at abcdef12, gates 2 of 2 green; fwd\)$/);
  const v0 = buildPath({ tree: gt, ix, config: { path: { plan: "GANTT.md", target: "M1" } }, forward: null });
  assert.match(v0.all.find((t) => t.id === "D1").standing.words, /not started/);   // without runs: the plan row
  const v = buildPath({ tree: gt, ix, config: { path: { plan: "GANTT.md", target: "M1" } }, forward: null, runs: R });
  const d1 = v.all.find((t) => t.id === "D1");
  assert.doesNotMatch(d1.standing.words, /not started|planned/);
  assert.match(d1.standing.words, /^proved, 4 of 4/);
  assert.deepEqual(v.startable.computed, ["D2"]);
  const p = renderPath(v).join("\n");
  assert.doesNotMatch(p, /D1 not started/);
  assert.match(p, /STARTABLE NOW \(computed: not met and not run, requirements all met or run, or none\): D2/);
  const G = buildGoals({ tree: gt, forward: null, v, W: null, config: { path: { plan: "GANTT.md" } }, legsByTask: null, runs: R });
  const g = renderGoals(G).join("\n");
  assert.doesNotMatch(g, /D1 can start today/);
  assert.match(g, /D2 can start today/);
  assert.match(g, /RUN \(frozen stake run[^)]*\): D1 \(proved, 4 of 4/);
  const M = buildMilestones({ G, v });
  assert.deepEqual([M[0].run, M[0].startable, M[0].next], [["D1"], ["D2"], ["D2", "D3"]]);
  assert.match(renderTaskRuns("D1", R).join("\n"), /D1 PROVED \(4 of 4 staked statements\), RUN \[fwd\]/);
  // a rule answer naming NOT-DECIDED keeps it RUN, not PROVED, and says why
  fs.writeFileSync(rf, fs.readFileSync(rf, "utf8").replace("| MAIN | PROVED-AS-STATED (1 of 3)", "| MAIN | NOT-DECIDED (1 of 3)"));
  const R2 = readRuns([{ label: "fwd", dir: gt }]);
  assert.equal(R2.best("D1").proved, false);
  assert.match(R2.words("D1"), /^run \(/);
  assert.match(renderTaskRuns("D1", R2).join("\n"), /not PROVED by the rule: rule answers MAIN name/);
  void runWords;
});

test("several trees: forward stores merge by record id (latest found, then the later store); Lean names resolve in the first tree holding them", () => {
  const fa = path.join(root, "fwdA"), fb = path.join(root, "fwdB");
  w(path.join(fa, "e1/records/r1.json"), JSON.stringify({ id: "r1", type: "statement", found: "2026-12-18", says: "old" }));
  w(path.join(fa, "e2/records/r2.json"), JSON.stringify({ id: "r2", type: "statement", found: "2026-12-19", says: "only A" }));
  w(path.join(fb, "e1/records/r1.json"), JSON.stringify({ id: "r1", type: "statement", found: "2026-12-19", says: "new" }));
  w(path.join(fb, "e1/records/r3.json"), JSON.stringify({ id: "r3", type: "statement", found: "2026-12-19", says: "only B" }));
  const F = loadForwards([fa, fb]);
  assert.deepEqual(F.records.map((r) => `${r.id} ${r.says}`).sort(), ["r1 new", "r2 only A", "r3 only B"]);
  assert.deepEqual(F.experiments, ["e1", "e2"]);
  const la = path.join(root, "leanA"), lb = path.join(root, "leanB");
  w(path.join(la, "lean/CIRISHolon/One.lean"), "theorem one_eq : 1 = 1 := rfl\n");
  w(path.join(lb, "lean/CIRISHolon/Two.lean"), "theorem two_eq : 2 = 2 := rfl\n");
  setLeanTrees(la, [lb]);
  const lx = leanIndex2(la, {});
  assert.ok([...lx.where.keys()].some((k) => /two_eq/.test(k)), "a theorem only the second tree holds resolves");
  assert.ok([...lx.where.keys()].some((k) => /one_eq/.test(k)));
  setLeanTrees(la, []);
});

test("brief: a run task that needed nothing first does not say it can start now", () => {
  const L = renderBrief({ task: "D1", title: "First.", standing: "proved, 4 of 4 staked statements (frozen stake D1_STAKE.md at abcdef12, gates 2 of 2 green; fwd)", critical: true, layer: 1, target: "M1", standsOn: { direct: [], further: [] }, against: [], behind: [], dependents: [], drawnFrom: { lean: "x", plan: "y" }, legs: [], lessons: [], onRecord: [], request: [] }, {}).join("\n");
  assert.doesNotMatch(L, /can start now/);
});

// ------------------------------------------------------------------ MET, JSON gate lines, the close-out
import { metOf, renderMet, checkLean } from "./met.mjs";
import { readCloseout, closeoutLine } from "./closeout.mjs";
import { jsonGateRows } from "./runs.mjs";

function metTree(dir, { sorry = false, ind = true } = {}) {
  runTree(dir, { withInd: false });
  const rf = path.join(dir, "conformance/u/D1_RESULTS.md");
  fs.writeFileSync(rf, fs.readFileSync(rf, "utf8") + (ind ? "\n## Finding after the independent read: none\n" : ""));
  w(path.join(dir, "lean/CIRISHolon.lean"), "import CIRISHolon.Cell\n");
  w(path.join(dir, "lean/CIRISHolon/Cell.lean"), `/-! a cell; the word sorry in a comment is not code -/\ntheorem cell_count : 2 = 2 := ${sorry ? "sorry" : "rfl"}\ntheorem other : 1 = 1 := rfl\n`);
  w(path.join(dir, "GANTT.md"), ["# Plan", "", "| Milestone | Total | Tasks added at this milestone | Evidence required |", "|---|---:|---|---|",
    "| M1 · Interacting | 2 | D1–D2 | [IV](papers/IV.md): derive. |", "",
    "| Tasks | Requires | Deliverable |", "|---|---|---|", "| D1 | — | Fix the cell, and its count, in Lean. |", "| D2 | D1 | Second. |", ""].join("\n"));
  return dir;
}
const MET = { tasks: { D1: [
  { clause: "Fix the cell", by: ["lean/CIRISHolon/Cell.lean#cell_count", "rule:MAIN", "gate:G1"] },
  { clause: "and its count", by: ["lean/CIRISHolon/Cell.lean#other", "rule:DEPTH"] },
  { clause: "in Lean", by: ["root:lean/CIRISHolon/Cell.lean"] },
] } };

test("MET: RUN, the independent read, and every clause of the plan row tied and checked by code; else the clause prints OWED in its words", () => {
  const gt = metTree(path.join(root, "met1"));
  const row = "Fix the cell, and its count, in Lean, and no more.";
  const R = readRuns([{ label: "t", dir: gt }], { met: MET, rowOf: (id) => (id === "D1" ? row : null) });
  assert.equal(R.isMet("D1"), true);
  assert.match(R.words("D1"), /^met, run \(/);
  const v = buildPath({ tree: gt, ix, config: { path: { plan: "GANTT.md", target: "M1" } }, forward: null, runs: R });
  const G = buildGoals({ tree: gt, forward: null, v, W: null, config: { path: { plan: "GANTT.md" } }, legsByTask: null, runs: R });
  const M = buildMilestones({ G, v });
  assert.deepEqual([M[0].met, M[0].startable], [["D1"], ["D2"]]);
  assert.match(renderTaskRuns("D1", R).join("\n"), /MET: 3 of 3 clauses of the plan row covered/);
  // a tie that fails (sorry in the code), a clause not in the row, a rule with no answer: OWED, the task stays RUN
  const bad = { tasks: { D1: [...MET.tasks.D1, { clause: "with every word", by: ["rule:MAIN"] }, { clause: "and no more", by: [] , note: "the stake gives none" }] } };
  const R2 = readRuns([{ label: "t", dir: gt }], { met: bad, rowOf: () => row });
  const x = R2.met("D1");
  assert.equal(x.met, false);
  assert.deepEqual(x.owed.map((c) => c.clause), ["with every word", "and no more"]);
  const t = renderMet(x).join("\n");
  assert.match(t, /OWED: "with every word" \(these words are not in the plan row\)/);
  assert.match(t, /OWED: "and no more" \[the stake gives none\]/);
  assert.match(R2.words("D1"), /MET not: 2 clauses owed, owed "with every word", "and no more"/);
  const gs = metTree(path.join(root, "met2"), { sorry: true });
  assert.equal(checkLean([{ label: "t", dir: gs }], "lean/CIRISHolon/Cell.lean", "cell_count").ok, false);
  assert.equal(checkLean([{ label: "t", dir: gs }], "lean/CIRISHolon/Cell.lean", "other").ok, true);
  assert.equal(readRuns([{ label: "t", dir: gs }], { met: MET, rowOf: () => row }).isMet("D1"), false);
  // no independent read in the results: not met, and it says so
  const gi = metTree(path.join(root, "met3"), { ind: false });
  const xi = readRuns([{ label: "t", dir: gi }], { met: MET, rowOf: () => row }).met("D1");
  assert.equal(xi.met, false);
  assert.match(xi.why, /no independent read/);
  void metOf;
});

test("gates: JSON gate lines in a log the results name follow the table, so a later run of a gate stands", () => {
  assert.deepEqual(jsonGateRows('{"gate":"G-X","green":true}\n{"gate":"G-X","L":12}\nnot json\n{"gate":"G-Y","green":false,"note":"gates nothing"}\n').map((r) => [r.id, r.status, r.gating]), [["G-X", "green", true], ["G-Y", "not green", false]]);
  const gt = runTree(path.join(root, "jsongates"), { secondGate: "no" });
  w(path.join(gt, "conformance/u/d1_runs/logs/amend_gates.log"), '{"gate":"G1","green":true,"plant":{"convicted":true}}\n{"gate":"G-NEW","green":true}\n');
  const rf = path.join(gt, "conformance/u/D1_RESULTS.md");
  fs.writeFileSync(rf, fs.readFileSync(rf, "utf8") + "\nAmendment gates: `amend_gates.log`.\n");
  const [r] = runsInTree(gt, "x");
  assert.deepEqual([r.gates.green, r.gates.gating, r.run], [3, 3, true]);
  assert.match(r.gates.source, /JSON gate lines in 1 log it names \(amend_gates\.log\)/);
});

test("close-out: a milestone's replay printed from its folder; a CI log line says reproduced on Linux, else the page's own words", () => {
  const t = path.join(root, "closeout");
  w(path.join(t, "conformance/m1/M1_STANDING.md"), "# M1\n\nComputations: 42 manifest lines, 38 run twice, 2 modules. All 38 reruns equal their first pass.\n\n**III-rate NOT REPRODUCED on arm64 macOS** (1184 of 1296).\n");
  const c = { milestone: "M1", dir: "conformance/m1", page: "M1_STANDING.md" };
  assert.equal(closeoutLine(readCloseout([{ label: "main", dir: t }], c)), "close-out replay (conformance/m1/M1_STANDING.md, main; not a stake): 42 manifest lines, 38 rerun equal; III-rate not reproduced on arm64 macOS; no CI result recorded under conformance/m1/");
  w(path.join(t, "conformance/m1/iii_rate/ci.log"), "modes passing 1296 of 1296\nIII-rate (default): REPRODUCED (byte-equal to the record)\n");
  assert.match(closeoutLine(readCloseout([{ label: "main", dir: t }], c)), /38 rerun equal; III-rate \(default\) reproduced on Linux CI \(conformance\/m1\/iii_rate\/ci\.log\)$/);
});

// ------------------------------------------------------------------ the operative answer, a list of theorems, "qualifies" as a proposal
import { operative } from "./runs.mjs";
import { theoremOf as theoremOf2 } from "./graph.mjs";

test("answers: a literal reading kept as history beside an amendment's answer is not the answer; the amendment is printed", () => {
  const cell = "ALL-AS-STATED (1 of 3) under amendment 3 (literal reading: L2 NOT-DECIDED); the literal word of 4.1 gives the tuple (AS-STATED, NOT-DECIDED, AS-STATED x 11); the ruling is open";
  const op = operative(cell);
  assert.equal(op.amendment, 3);
  assert.doesNotMatch(op.text, /NOT-DECIDED/);
  assert.match(op.text, /ALL-AS-STATED \(1 of 3\) under amendment 3/);
  assert.equal(operative("NOT-DECIDED (literal reading)").text, "NOT-DECIDED (literal reading)");   // no amendment: untouched
  const rules = new Map([["LEAN", ["ALL-AS-STATED", "AS-STATED", "NOT-DECIDED"]]]);
  const a = answersOf(`| rule | answer | expected |\n|---|---|---|\n| LEAN | ${cell} | ALL-AS-STATED |\n`, rules)[0];
  assert.equal(a.answer, "ALL-AS-STATED, standing under amendment 3 (the literal reading kept as history)");
});

test("places: 'theorems X (line 190), Y' names X, never a theorem called 'theorems'", () => {
  assert.equal(theoremOf2({ path: "lean/CIRISHolon/Cell.lean", at: "theorems card_cell_oneWord (line 190), table_fine (200)" }), "theorem:Cell.card_cell_oneWord");
  assert.equal(theoremOf2({ path: "lean/CIRISHolon/Cell.lean", at: "section 5" }), null);
});

test("legs, a proposal: 'qualifies' from a proved or run result is support with scope only when asked; 'corrects' stays against", () => {
  const D = { claim: { class: "derived", against: ["r.proof qualifies c", "r.note corrects c"] }, proof: { theorems: [{ theorem: "F.t", at: "F.lean:1", inputs: [] }], ruled: [] }, evidence: [], ties: { theorems: [], records: [], derivations: [], against: [], other: 0, background: 0 } };
  const before = weighLeg(D, {});
  assert.equal(before.colour, "amber, against");
  assert.deepEqual(before.qualifiesAgainst, ["r.proof qualifies c"]);
  const after = weighLeg(D, { qualifiesSupport: true, isResult: (id) => id === "r.proof" });
  assert.deepEqual(after.scoped, ["r.proof qualifies c"]);
  assert.equal(after.colour, "amber, against");   // "corrects" still counts
  const D2 = { ...D, claim: { ...D.claim, against: ["r.proof qualifies c"] } };
  assert.equal(weighLeg(D2, { qualifiesSupport: true, isResult: () => true }).colour, "thick green");
  assert.equal(weighLeg(D2, { qualifiesSupport: true, isResult: () => false }).colour, "amber, against");
});

// ------------------------------------------------------------------ the against rule applied; superseded drafts; a read recorded in an amendment
import { supersession } from "./legs.mjs";

test("legs: qualifies from a proof or run is support with scope; corrects counts against; a superseded draft's or a bare choice's link weighs nothing", () => {
  const D = { claim: { class: "derived", against: ["r.proof qualifies c", "old.choice corrects c"] }, proof: { theorems: [{ theorem: "F.t", at: "F.lean:1", inputs: [] }], ruled: [] }, evidence: [], ties: { theorems: [], records: [], derivations: [], against: [], other: 0, background: 0 } };
  const w0 = weighLeg(D, { qualifiesSupport: true, isResult: (id) => id === "r.proof" });
  assert.equal(w0.colour, "amber, against");                 // corrects still counts
  const w1 = weighLeg(D, { qualifiesSupport: true, isResult: (id) => id === "r.proof", setAside: (id) => id === "old.choice" });
  assert.equal(w1.colour, "thick green");
  assert.deepEqual([w1.scoped, w1.setAside], [["r.proof qualifies c"], ["old.choice corrects c"]]);
  assert.match(w1.why, /1 qualifies from a proved or run result: support with scope/);
  // supersession: draft 1 not frozen, the frozen stake 2's head says it replaces draft 1 by name
  const st = path.join(root, "supersede");
  w(path.join(st, "c/X_STAKE.md"), "# X: draft 1\n\nDRAFT 1. Not frozen.\n");
  w(path.join(st, "c/X_STAKE_2.md"), "# X: draft 2. FROZEN 2026-12-19\n\nNo one has reviewed it. It replaces draft 1 (`c/X_STAKE.md` at 658e11b1), which the readers refused.\n");
  w(path.join(st, "c/Y_STAKE.md"), "# Y. Frozen 2026-12-02, before any run.\n");
  w(path.join(st, "c/Z_STAKE.md"), "# Z\n\nWritten before any instrument. The keystone under `c/Y_STAKE.md`.\n");
  const rec = (e, kind, stake) => ({ _experiment: e, kind, grounds: [{ role: "source", ref: { place: { path: stake } } }] });
  const S = supersession([rec("e1", "choice", "c/X_STAKE.md"), rec("e1", "question", "c/X_STAKE.md"), rec("e2", "choice", "c/X_STAKE_2.md"), rec("e3", "choice", "c/Z_STAKE.md"), rec("e4", "choice", "c/Y_STAKE.md")], st);
  assert.deepEqual([...S.supersededExp], ["e1"]);            // Z is named by no frozen stake as replaced
});

test("runs: an independent read recorded in an amendment beside the stake counts; one before any read does not", () => {
  const gt = runTree(path.join(root, "amendread"));
  w(path.join(gt, "conformance/u/D1_AMEND1.md"), "# D1, amendment 1: gate faults found by an independent reader, before any read\n");
  assert.equal(runsInTree(gt, "x")[0].independent.length, 0);
  w(path.join(gt, "conformance/u/D1_AMEND2.md"), "# D1, amendment 2: what the result holds (wording after an independent reading; no answer changed)\n");
  const r = runsInTree(gt, "x")[0];
  assert.equal(r.independent.length, 1);
  assert.match(r.independent[0].heading, /^D1_AMEND2\.md:1: D1, amendment 2: what the result holds \(wording after an independent reading/);
});

// ------------------------------------------------------------------ evaluation rows keyed to their records; a link against its target only
import { assignRows } from "./clusters.mjs";
import { tiesOf as tiesOf2 } from "./legs.mjs";

test("evaluation rows belong to the records they were written for, never to a bare line; a record added later gets none", () => {
  const rows = [{ line: 56, claim: "Causal folding lets larger systems be checked against smaller ones.", class: "measured, tentative" }, { line: 412, claim: "The engine's antimatter frame equals the adjoint.", class: "measured" }, { line: 412, claim: "The two sectors are one walk with reads one frame apart.", class: "derived, checked" }];
  const recs = [
    { id: "s.l56.larger", says: "Causal folding lets larger systems be checked against smaller exact ones, reworded." },
    { id: "s.l56.reader_new", says: "With the reader in the state the six contacts give 48." },
    { id: "s.l412.adjoint", says: "The engine's antimatter frame equals the adjoint of its matter frame." },
    { id: "s.l412.sectors", says: "The two sectors are one walk with reads one frame apart." },
    { id: "s.l412.so10_new", says: "SO10Forced proves ten owed statements." },
  ];
  const M = assignRows(rows, recs, new Set(["s.l56.larger", "s.l412.adjoint", "s.l412.sectors"]));
  assert.equal(M.get("s.l56.larger").class, "measured, tentative");
  assert.equal(M.get("s.l412.adjoint").class, "measured");
  assert.equal(M.get("s.l412.sectors").class, "derived, checked");
  assert.equal(M.has("s.l56.reader_new"), false);
  assert.equal(M.has("s.l412.so10_new"), false);
});

test("a corrects link counts against its target only, not against the record that corrects", () => {
  const link = { id: "k", type: "link", relation: "corrects", from: { record: "new.claim" }, to: { record: "old.claim" } };
  const byId = new Map([["new.claim", { id: "new.claim", grounds: [] }], ["old.claim", { id: "old.claim", grounds: [] }]]);
  const C = { _c: { byId, linkBy: new Map([["new.claim", [link]], ["old.claim", [link]]]), cmpBy: new Map(), exactOf: new Map(), nearOf: new Map(), expOf: new Map() } };
  const t = (claim) => tiesOf2({ claim, tasks: [], C, m: { _g: { rec: byId } }, tree: root, cfg: {}, help: null, reties: null }).against;
  assert.deepEqual(t("old.claim"), ["new.claim corrects old.claim"]);
  assert.deepEqual(t("new.claim"), []);
});

test("places: 'file header' or 'file' names no theorem", () => {
  assert.equal(theoremOf2({ path: "lean/CIRISHolon/A5OmittedBound.lean", at: "file header" }), null);
  assert.equal(theoremOf2({ path: "lean/CIRISHolon/SO10Forced.lean", at: "file, SO10-FORCED-1's owed statements" }), null);
});

test("legs: a debt is a record whose id slug carries owed, with no proof or run of its own: red; a result naming a debt is not", () => {
  const D = (id, says, label = null, own = false) => ({ claim: { id, says, label, class: "", against: [], strength: "open", ownProofOrRun: own }, proof: { theorems: [], ruled: [] }, evidence: [{ record: "paid.thm", experiment: "e1" }], ties: { theorems: [], records: [], derivations: [], against: [], other: 0, background: 0 } });
  const l88 = weighLeg(D("steelman.l88.rca_takes_owed_hypotheses", "The relational chain takes the return algebra and the effective cone, both owed (F10c, B14, B16), as hypotheses."));
  assert.equal(l88.colour, "red"); assert.match(l88.why, /a debt: its id rca_takes_owed_hypotheses names it owed/);
  assert.equal(weighLeg(D("steelman.l836.turning_contact_owed", "Owed is the contact that turns the walk.")).colour, "red");
  assert.notEqual(weighLeg(D("steelman.l387.five_bit_code_credit", "The walk builds on that code, a convergent finding credited to them.", "prior art")).colour, "red");
  assert.notEqual(weighLeg(D("steelman.l739.stop_mixing", "The stop mixing follows from a ruling.")).colour, "red");
  const l64 = weighLeg(D("steelman.l64.m1_audited_replayed", "M1 is audited and replayed; owed for M1 are Lean statements for six rows."));
  assert.notEqual(l64.colour, "red");
  assert.match(l64.why, /owed, as its sentence says \(scope\): "owed for M1 are Lean statements for six rows"/);
  assert.notEqual(weighLeg(D("steelman.lx.y_owed", "Owed.", null, true)).colour, "red");
});

// ------------------------------------------------------------------ --appendix: the blueprint appendices of a paper
function appendixTree(dir) {
  const W = (p, t) => w(path.join(dir, p), t);
  const gg = (...a) => execFileSync("git", ["-C", dir, "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", ...a], { encoding: "utf8" }).trim();
  fs.mkdirSync(dir, { recursive: true }); gg("init", "-q");
  W("lean/CIRISHolon.lean", "import CIRISHolon.Walk\n");
  W("lean/CIRISHolon/Walk.lean", "namespace CIRISHolon.Walk\n\ndef frame (n : Nat) : Nat := n + 1\n\n/-- one cell a frame; a comment saying sorry is no sorry -/\ntheorem top_speed (n : Nat) : frame n = n + 1 := rfl\n\ntheorem gap_owed : 1 = 1 := by\n  sorry\n\ntheorem pinned_one : True := trivial\n\ntheorem two_add : 1 + 1 = 2 := rfl\n\nend CIRISHolon.Walk\n");
  W("lean/CIRISHolon/Side.lean", "import CIRISHolon.Walk\nnamespace CIRISHolon.Side\nopen Walk\n\ntheorem uses_frame : frame 0 = 1 := rfl\n\nend CIRISHolon.Side\n");
  W("lean/Audit/AxiomAudit.lean", "import CIRISHolon\nassert_namespace_clean CIRISHolon\nassert_standard_axioms CIRISHolon.Walk.pinned_one\n");
  W("conformance/m1/LEAN_NAMES.tsv", "name\tmodule\tdeclared_at\tin_root_closure\tbuilt\taxioms\nWalk.top_speed\tCIRISHolon.Walk\tx\tyes\tyes\tpropext\n");
  W("conformance/RUN1_STAKE.md", "# RUN-1 stake: does the walk move one cell\n\nNot yet frozen.\n\nwitness: `CIRISHolon.Walk.top_speed`\n");
  gg("add", "."); gg("commit", "-q", "-m", "draft");
  W("conformance/RUN1_STAKE.md", "# RUN-1 stake (FROZEN 2026-12-01): does the walk move one cell\n\nwitness: `CIRISHolon.Walk.top_speed`\n");
  gg("add", "."); gg("commit", "-q", "-m", "freeze");
  const frozeAt = gg("rev-parse", "HEAD");
  W("conformance/RUN1_RESULTS.md", `# RUN-1 results\n\nStake \`RUN1_STAKE.md\` (frozen ${frozeAt.slice(0, 8)}). Instrument: the kernel (\`run1/kernel.wasm\`, sha256 \`abcdef1234567890\`), host \`run1/h.mjs\`.\n\n## The branch: ONE\n\n## To reproduce\n\n\`\`\`\nnode run1/h.mjs --all\n\`\`\`\n`);
  W("conformance/OPEN2_STAKE.md", "# OPEN-2 stake (FROZEN 2026-12-02): the ratio\n\n## Branches\n- K: kills\n");
  W("conformance/BLIND3_STAKE.md", "# BLIND-3 stake (FROZEN 2026-12-03): how far does a read reach\n\nSealed answers below; blind.\n\nSECRET-VALUE-42\n");
  W("conformance/DRAFT4_STAKE.md", "# DRAFT4 stake: DRAFT, not frozen\n");
  gg("add", "."); gg("commit", "-q", "-m", "results");
  W("paper.md", [
    "# A paper", "",
    "**Definition 1.1 (Frame).** A frame adds one.", "<!-- {#def:1.1} lean: Walk.frame -->", "",
    "**Theorem 2.1 (Top speed).** ✓ One cell a frame.", "<!-- {#thm:2.1} lean: Walk.top_speed -->", "",
    "**Theorem 2.2 (Owed).** ✓ Marked proved, owed in the tree.", "<!-- {#thm:2.2} lean: Walk.gap_owed, Walk.nowhere -->", "",
    "**Proposition 2.3 (Side).** ✓ Uses the frame from another file under an open.", "<!-- {#prop:2.3} lean: Side.uses_frame, Walk.pinned_one; convergent: Other:Core.Third.coins -->", "",
    "**Computation C.1 (One cell).** ◇ Run under a frozen stake.", "<!-- {#comp:C.1} run: conformance/RUN1_RESULTS.md; uses: def:1.1 -->", "",
    "**Prediction 5.1 (Ratio).** ○ Frozen and unread.", "<!-- {#pred:5.1} stake: conformance/OPEN2_STAKE.md, conformance/BLIND3_STAKE.md, conformance/DRAFT4_STAKE.md; test: OPEN-2 -->", "",
    "**Theorem 6.1 (Stray).** ✓ No marker.", "",
    "**Theorem 6.2 (On paper).** △ Proved on paper; names a proved declaration.", "<!-- {#thm:6.2} lean: Walk.pinned_one -->", "",
    "**Ruling 6.3 (Ruled).** ⚑ A ruled value.", "<!-- {#rul:6.3} -->", "",
    "**Lemma 6.4 (Arithmetic).** ✓ A lemma, numbered and checked.", "<!-- {#lemma:6.4} lean: Walk.two_add -->", "",
    "**Remark 6.5 (Registered).** A remark citing a registered stake.", "<!-- {#rem:6.5} stake: conformance/OPEN2_STAKE.md -->", "",
    "## Appendix F. Formal verification", "", "**Theorem 9.9 (Not read).** ✓", "<!-- {#thm:9.9} lean: Walk.frame -->",
  ].join("\n"));
  gg("add", "."); gg("commit", "-q", "-m", "paper");
  return { frozeAt, head: gg("rev-parse", "HEAD") };
}

test("--appendix: markers parsed; F reads proved, owed and sorry from the tree, the root import list, and axioms pinned, printed or swept", () => {
  const dir = path.join(root, "appendix-tree"); const T = appendixTree(dir);
  const P = parsePaper(fs.readFileSync(path.join(dir, "paper.md"), "utf8"));
  assert.deepEqual(P.results.map((r) => `${r.kind} ${r.number}${r.mark || ""}`), ["Definition 1.1", "Theorem 2.1✓", "Theorem 2.2✓", "Proposition 2.3✓", "Computation C.1◇", "Prediction 5.1○", "Theorem 6.1✓", "Theorem 6.2△", "Ruling 6.3⚑", "Lemma 6.4✓", "Remark 6.5"]);
  assert.equal(P.results.find((r) => r.kind === "Remark").label, "rem:6.5"); // a Remark is a numbered result with a marker
  assert.ok(P.notes.some((n) => /Theorem 6\.1 has no marker/.test(n)));
  const X = buildAppendix({ tree: dir, paper: path.join(dir, "paper.md") });
  const d = (n) => X.results.flatMap((r) => r.decls).find((x) => x.name === n);
  assert.equal(d("Walk.top_speed").status, "proved"); // a comment saying sorry is no sorry
  assert.match(d("Walk.top_speed").axioms, /printed/);
  assert.equal(d("Walk.gap_owed").status, "owed"); assert.equal(d("Walk.gap_owed").why, "holds sorry");
  assert.equal(d("Walk.nowhere").status, "owed");
  assert.match(d("Walk.pinned_one").axioms, /pinned by name/);
  assert.match(d("Walk.frame").axioms, /namespace sweep/);
  assert.equal(d("Side.uses_frame").inRoot, false);
  assert.ok(X.notes.some((n) => /Theorem 2\.2 is marked ✓ and the tree says owed/.test(n)));
  assert.ok(X.notes.some((n) => /Theorem 6\.1 is marked ✓ and names no Lean declaration/.test(n)));
  assert.ok(X.notes.some((n) => /Theorem 6\.2 is marked △ .* mark it ✓/.test(n)), "a △ result whose declarations are all proved is flagged");
  const out = renderAppendix(X, { command: "node graph.mjs --appendix paper.md" }).join("\n");
  assert.ok(out.startsWith(`## Appendix F. Formal verification\n\n*Appendices F, C, P and D are generated by \`node graph.mjs --appendix paper.md\` at repository commit \`${T.head.slice(0, 12)}\``));
  assert.match(out, /\| F\.1 \| Definition 1\.1 \| Frame \| `Walk\.frame` \| `CIRISHolon\.Walk` \| proved, no sorry \|/);
  assert.match(out, /proved, no sorry; not in the root import list/);
  assert.match(out, /\| Proposition 2\.3 \| Other \| `Core\.Third\.coins` \|/); // a convergent result elsewhere, cited, not checked
  assert.ok(!/Theorem 9\.9/.test(out), "nothing after ## Appendix is a result");
});

test("--appendix: C gives stake, freeze commit, instrument and digest, results digest and the reproduction command; P lists sealed stakes by question only and never opens them", () => {
  const dir = path.join(root, "appendix-tree"); const frozeAt = execFileSync("git", ["-C", dir, "log", "--format=%H", "--grep=^freeze$"], { encoding: "utf8" }).trim();
  const X = buildAppendix({ tree: dir, paper: path.join(dir, "paper.md") });
  const c = X.C.find((x) => x.result.number === "C.1");
  assert.equal(c.stake, "conformance/RUN1_STAKE.md");
  assert.equal(c.freeze, frozeAt.slice(0, 8));
  assert.equal(c.instrument.file, "run1/kernel.wasm"); assert.equal(c.instrument.digest, "abcdef1234567890");
  assert.equal(c.reproduce, "node run1/h.mjs --all");
  assert.equal(c.digest, sha(fs.readFileSync(path.join(dir, "conformance/RUN1_RESULTS.md"), "utf8")).slice(0, 12));
  const st = (f) => X.P.find((s) => s.stake === `conformance/${f}`);
  assert.equal(st("RUN1_STAKE.md").read, true); assert.equal(st("RUN1_STAKE.md").date, "2026-12-01");
  assert.equal(st("OPEN2_STAKE.md").read, false); assert.equal(st("OPEN2_STAKE.md").frozen, true);
  assert.ok(st("OPEN2_STAKE.md").commit, "the freeze commit is found in git when the head names none");
  assert.equal(st("BLIND3_STAKE.md").blind, true);
  assert.equal(st("DRAFT4_STAKE.md").frozen, false);
  const out = renderAppendix(X).join("\n");
  assert.ok(!out.includes("SECRET-VALUE-42"), "a sealed stake is never opened past its head");
  assert.match(out, /how far does a read reach \(sealed\) \| 2026-12-03 \| `[0-9a-f]{8}` \| sealed, not opened \|/);
  assert.match(out, /`node run1\/h\.mjs --all`/);
  assert.match(out, /\| not registered as frozen \| none recorded \|/);
  // C has no instrument or reproduce column: the table is stake, freeze and results; the commands are listed once below it
  assert.match(out, /\| result \| registration \| frozen at \| results \(sha-256\) \|\n\|---\|---\|---\|---\|/);
  // P prints the question without the freeze notice or a work-item code
  assert.match(out, /\| `conformance\/RUN1_STAKE\.md` \| RUN-1 stake: does the walk move one cell \| 2026-12-01 \|/);
  assert.equal(questionOf("A9a: the local state of a cell (LOCAL-STATE-2). FROZEN 2026-12-19 under the lead's approval (draft 2)"), "the local state of a cell (LOCAL-STATE-2)");
  assert.equal(questionOf("F3a (G6): what a contact must do. STAKE. FROZEN 2026-12-19 under approval"), "what a contact must do");
  assert.equal(questionOf("HOP-READ-1 stake (FROZEN 2026-12-15): the third pair's take"), "HOP-READ-1 stake: the third pair's take");
  assert.ok(!/instrument \(digest\)|\| reproduce \||not recorded in the results' head|not given in the results/.test(out));
  assert.match(out, /Commands the results files name:\n\n- Computation C\.1, `conformance\/RUN1_RESULTS\.md`: `node run1\/h\.mjs --all`/);
  assert.ok(st("OPEN2_STAKE.md"), "a Remark's stake is listed in P");
});

test("--appendix: the reproduction command is read from a code block, a command_runs line, an inline command, or the head's driver", () => {
  assert.equal(reproductionOf("# R\n\n## To reproduce\n\n```\nnode a.mjs\n```\n"), "node a.mjs");
  assert.equal(reproductionOf("# R\n\ncommand_runs: node e.mjs --all; node e.mjs --all --reverse\n"), "node e.mjs --all; node e.mjs --all --reverse");
  assert.equal(reproductionOf("# R\n\n- Run 1: `lake env lean CIRISHolon/X.lean` from `lean/`\n"), "lake env lean CIRISHolon/X.lean");
  assert.equal(reproductionOf("# R\n\nDriver: `engine/kernel/w.mjs` on `kernel.wasm`.\n"), "node engine/kernel/w.mjs");
  assert.equal(reproductionOf("# R\n\nstage `a8` and driver `run8.sh` (c76f7106).\n"), "bash run8.sh");
  assert.equal(reproductionOf("# R\n\nrun twice by `conformance/m1/replay.sh` from the manifest.\n"), "bash conformance/m1/replay.sh");
  assert.equal(reproductionOf("# R\n\nCode `engine/crates/holon-baryo/examples/frame_derive.rs`; output `RUN.txt`.\n"), "(from engine/) cargo run --release -p holon-baryo --example frame_derive");
  assert.equal(reproductionOf("# R\n\nNothing here runs.\n"), null);
});

test("--appendix: D finds uses stated, Lean citations in the same file and under an open, and the stake's witness line", () => {
  const dir = path.join(root, "appendix-tree");
  const X = buildAppendix({ tree: dir, paper: path.join(dir, "paper.md") });
  const u = (n) => (X.D.find((x) => x.result.number === n).uses);
  assert.deepEqual(u("2.1"), [{ ref: "Definition 1.1", how: ["Lean"] }]);
  assert.deepEqual(u("2.3"), [{ ref: "Definition 1.1", how: ["Lean"] }]);
  assert.deepEqual(u("C.1").map((x) => `${x.ref}:${x.how.join("+")}`).sort(), ["Definition 1.1:stated", "Theorem 2.1:witness"]);
  assert.deepEqual(u("1.1"), []);
});

test("--appendix: a LaTeX paper's environments and comment markers parse as the markdown's do, and its appendices are longtables", () => {
  const dir = path.join(root, "appendix-tree");
  const md = fs.readFileSync(path.join(dir, "paper.md"), "utf8");
  const kinds = { "Definition": "definition", "Theorem": "theorem", "Proposition": "proposition", "Computation": "computation", "Prediction": "prediction", "Ruling": "ruling", "Lemma": "lemma", "Remark": "remark" };
  const marks = { "✓": " \\mkproved", "◇": " \\mkcomputed", "○": " \\mkopen", "△": " \\mkpaper", "⚑": " \\mkruled" };
  const out = ["\\documentclass{article}", "\\begin{document}"]; let open = null;
  for (const l of md.split("\n")) {
    const h = /^\*\*(\w+) ([\w.]+) \(([^)]*)\)\.\*\*\s*([✓◇○△⚑])?\s*(.*)$/.exec(l);
    const m = /^<!--\s*(\{#[\s\S]*?)\s*-->$/.exec(l);
    if (/^## Appendix/.test(l)) { if (open) out.push(`\\end{${open}}`); open = null; out.push("\\appendix"); continue; }
    if (h) { if (open) out.push(`\\end{${open}}`); open = kinds[h[1]]; out.push(`\\begin{${open}}[${h[2]} (${h[3]})]${h[4] ? marks[h[4]] : ""}`, h[5]); }
    else if (m) out.push(`% ${m[1]}`);
  }
  out.push("\\end{document}");
  fs.writeFileSync(path.join(dir, "paper.tex"), out.join("\n"));
  const T = parsePaper(out.join("\n")), M = parsePaper(md);
  assert.equal(T.tex, true);
  const sig = (P) => P.results.map((r) => `${r.kind} ${r.number} ${r.name} ${r.mark || "-"} ${r.label} ${r.lean.join(",")} ${r.uses.join(",")} ${r.stake.join(",")}`);
  assert.deepEqual(sig(T), sig(M));
  const X = buildAppendix({ tree: dir, paper: path.join(dir, "paper.tex"), cfg: { questions: { "conformance/OPEN2_STAKE.md": "What is the ratio?" } } });
  const tex = renderAppendix(X).join("\n");
  assert.match(tex, /^\\section\*\{Appendix F\. Formal verification\}/);
  assert.match(tex, /\\begin\{longtable\}/);
  assert.match(tex, /\\texttt\{Walk\.\\allowbreak\{\}top\\_\\allowbreak\{\}speed\}/);
  // every column ragged right, and the widths sum to the line
  const specs = [...tex.matchAll(/\\begin\{longtable\}\{(.*)\}$/gm)].map((m) => m[1]);
  assert.ok(specs.length >= 3);
  for (const sp of specs) {
    const fr = [...sp.matchAll(/>\{\\raggedright\\arraybackslash\}p\{\\dimexpr ([0-9.]+)\\linewidth-2\\tabcolsep\\relax\}/g)].map((m) => Number(m[1]));
    assert.equal(fr.length, (sp.match(/p\{/g) || []).length, "every column is ragged right");
    assert.ok(Math.abs(fr.reduce((a, b) => a + b, 0) - 1) < 0.002, `widths sum to the line: ${fr}`);
  }
  // a module name breaks between words, ".." never splits, and the marks print as macros
  assert.equal(texCode("CIRISHolon.BeatNodesComplete"), "\\texttt{CIRISHolon.\\allowbreak{}Beat\\allowbreak{}Nodes\\allowbreak{}Complete}");
  assert.equal(texCode("lean --root=../conformance/unify"), "\\texttt{lean -{}-root=../\\allowbreak{}conformance/\\allowbreak{}unify}");
  assert.match(tex, /\\path\{conformance\/RUN1_RESULTS\.md\}/);
  assert.ok(!/^\|/m.test(tex), "no markdown table is left");
  assert.match(tex, /\\path\{conformance\/OPEN2_STAKE\.md\} & What is the ratio\? &/, "a configured question replaces the title");
  assert.ok(!/OPEN-2 stake/.test(tex));
  const tl = tex.split("\n");
  assert.ok(tl.every((l, i) => !/ & /.test(l) || /\\\\ \\addlinespace\[6pt\]$/.test(l) || tl[i + 1] === "\\midrule"), "every body row the same spacing");
  assert.match(tex, /\\textit\{Appendices F, C, P and D are generated at repository commit \\texttt\{[0-9a-f]{12}\}/, "emphasis across a code span");
  fs.rmSync(path.join(dir, "paper.tex"));
});

test("--appendix: the body counts results by kind and mark, and finds a Lean name or a path left in its prose", () => {
  const clean = bodyCounts(fs.readFileSync(path.join(root, "appendix-tree", "paper.md"), "utf8"));
  assert.deepEqual(clean.byKind, { Definition: 1, Theorem: 4, Proposition: 1, Computation: 1, Prediction: 1, Ruling: 1, Lemma: 1, Remark: 1 });
  assert.equal(clean.byMark["proved on paper"], 1); assert.equal(clean.byMark.ruled, 1);
  assert.equal(clean.byMark["proved and checked"], 5);
  assert.deepEqual(clean.leanRefs, []); assert.deepEqual(clean.paths, []);
  const dirty = bodyCounts("**Theorem 1.1 (X).** ✓ By `Walk.top_speed` in Walk.lean, see conformance/RUN1_RESULTS.md.\n<!-- {#thm:1.1} lean: Walk.top_speed -->\n");
  assert.equal(dirty.leanRefs.length, 2); assert.equal(dirty.paths.length, 1);
});

// ------------------------------------------------------------------ --paper PAPER.md: each result coloured from its Study record
import { buildPaperColours, renderPaperColours, paperRecordId } from "./paperview.mjs";
import { buildClusters as buildClusters3 } from "./clusters.mjs";

test("--paper PAPER.md: a checked proof is thick green; sorry, a module outside the root and a measured input are not; an identification on a proved result is proved and identified, a ruling on one stays grey; a prediction is grey; a part prints under its result", () => {
  const dir = path.join(root, "paper-colour-tree"), fwd = path.join(dir, "study", "forward");
  const W = (p, t) => w(path.join(dir, p), t);
  W("lean/CIRISHolon.lean", "import CIRISHolon.Walk\n");
  W("lean/CIRISHolon/Walk.lean", "namespace CIRISHolon.Walk\n\nstructure Rows where\n  a : Nat\n\ndef frame (n : Nat) : Nat := n + 1\n\ntheorem top_speed (n : Nat) : frame n = n + 1 := rfl\n\ntheorem gap_owed : 1 = 1 := by\n  sorry\n\ntheorem with_rows (r : Rows) : r.a = r.a := rfl\n\nend CIRISHolon.Walk\n");
  W("lean/CIRISHolon/Side.lean", "namespace CIRISHolon.Side\n\ntheorem off : True := trivial\n\nend CIRISHolon.Side\n");
  W("paper.md", [
    "**Definition 1.1 (Frame).** ✓ A frame adds one.", "<!-- {#def:1.1} lean: Walk.frame -->", "",
    "**Theorem 2.1 (Top speed).** ✓ One cell a frame.", "<!-- {#thm:2.1} lean: Walk.top_speed; uses: def:1.1 -->", "",
    "**Theorem 2.2 (Owed).** ✓ Marked proved, sorry in the tree.", "<!-- {#thm:2.2} lean: Walk.gap_owed -->", "",
    "**Theorem 2.3 (Off the root).** ✓ Its module is not imported.", "<!-- {#thm:2.3} lean: Side.off -->", "",
    "**Theorem 2.4 (Rows).** ✓ Takes the measured rows.", "<!-- {#thm:2.4} lean: Walk.with_rows -->", "",
    "**Ruling 2.5 (Ruled).** A value the lead ruled, on the top speed.", "<!-- {#rul:2.5} uses: thm:2.1 -->", "",
    "**Identification 3.1 (Speed is light).** ○ The top speed is light's.", "<!-- {#id:3.1} uses: thm:2.1; test: the cone -->", "",
    "**Prediction 5.1 (Ratio).** ○ The ratio is 33.", "<!-- {#pred:5.1} test: a measurement -->", "",
  ].join("\n"));
  const P = (p, at) => ({ place: { repo: "R/T", commit: "f".repeat(40), path: p, at } });
  const S = (id, kind, label, grounds, extra = {}) => ({ spec: "ciris/study/0", type: "statement", id, author: "t", held: "reported", kind, says: id, about: { what: "model", name: id }, when: "fixture", grounds: [{ role: "source", ref: P("paper.md", "line 1") }, ...grounds], native: { id, label }, ...extra });
  const proof = (file, name) => ({ role: "proof", ref: P(`lean/CIRISHolon/${file}.lean`, `${name}, line 1`) });
  const on = (id) => ({ role: "rests_on", ref: { record: id } });
  const recs = [
    S("paper.clean.def.1_1", "definition", "proved and checked; class: stated in Lean and checked", [proof("Walk", "frame")]),
    S("paper.clean.thm.2_1", "proof", "proved and checked; class: derived and checked", [proof("Walk", "top_speed"), on("paper.clean.def.1_1")], { strength: "proved" }),
    S("paper.clean.thm.2_1.part", "proof", "proved and checked; class: derived and checked", [proof("Walk", "with_rows"), on("paper.clean.thm.2_1")], { strength: "proved" }),
    S("paper.clean.thm.2_2", "proof", "proved and checked; class: derived and checked", [proof("Walk", "gap_owed")], { strength: "proved" }),
    S("paper.clean.thm.2_3", "proof", "proved and checked; class: derived and checked", [proof("Side", "off")], { strength: "proved" }),
    S("paper.clean.thm.2_4", "proof", "proved and checked; class: derived and checked", [proof("Walk", "with_rows")], { strength: "proved" }),
    S("paper.clean.rul.2_5", "choice", "ruling; class: ruling", [on("paper.clean.thm.2_1")]),
    S("paper.clean.id.3_1", "conclusion", "open; class: identification", [on("paper.clean.thm.2_1")], { strength: "wager" }),
    S("paper.clean.pred.5_1", "conclusion", "open; class: prediction", [], { strength: "open" }),
    // a claim the result supports, grounding on a theorem with a measured input: the link is the result's content, not support for it
    S("other.claim", "conclusion", "the claim", [proof("Walk", "with_rows")], { strength: "open" }),
    { spec: "ciris/study/0", type: "link", id: "paper.clean.thm.2_1.supports.other", author: "t", from: { record: "paper.clean.thm.2_1" }, relation: "supports", to: { record: "other.claim" }, because: "b" },
  ];
  for (const r of recs) w(path.join(fwd, "paper.clean", "records", r.id + ".json"), JSON.stringify(r));
  const cfgP = { ...config, clusters: { lean_inputs: { Rows: "measured" } } };
  const L = load({ store: field, tree: dir, config: cfgP, forward: fwd });
  const V = buildPaperColours({ C: buildClusters3(L.m, cfgP.clusters), m: L.m, tree: dir, forward: fwd, config: cfgP, paper: path.join(dir, "paper.md") });
  const c = (label) => V.rows.find((r) => r.label === label);
  assert.equal(paperRecordId("paper.clean", "Theorem", "2.29"), "paper.clean.thm.2_29");
  assert.equal(c("def:1.1").colour, "thick green");
  assert.equal(c("thm:2.1").colour, "thick green", c("thm:2.1").why);
  assert.deepEqual(c("thm:2.1").provedInputs, ["paper.clean.def.1_1"]);
  assert.notEqual(c("thm:2.2").colour, "thick green"); assert.match(c("thm:2.2").ownUnchecked[0], /sorry in its code/);
  assert.notEqual(c("thm:2.3").colour, "thick green"); assert.match(c("thm:2.3").ownUnchecked[0], /not in the root import list/);
  assert.equal(c("thm:2.4").colour, "amber"); assert.match(c("thm:2.4").why, /measured Lean input/);
  assert.equal(c("id:3.1").colour, "thick green"); assert.equal(c("id:3.1").identified, true);
  assert.equal(c("pred:5.1").colour, "grey");
  assert.equal(c("rul:2.5").colour, "grey"); // a proved input is folded into a proof or an identification, never into a ruling
  assert.deepEqual(c("thm:2.1").parts.map((q) => `${q.record} ${q.colour}`), ["paper.clean.thm.2_1.part amber"]);
  assert.deepEqual(V.proved, { total: 5, thick: 2 });
  const out = renderPaperColours(V).join("\n");
  assert.match(out, /Proved and checked in Lean \(mark ✓ and a lean: field\): 2 of 5 thick green\./);
  assert.match(out, /part: amber +paper\.clean\.thm\.2_1\.part/);
});

import { replayOf, ORDER as ORDER2 } from "./legs.mjs";
import { LEG_STYLE as LEG_STYLE2 } from "./picture.mjs";
test("replayed: a run ground marked replay on a file showing equal outputs, or two such files equal with the scheduler's lines removed; amber becomes replayed, a run made once stays amber", () => {
  const dir = path.join(root, "replay-tree");
  w(path.join(dir, "r/twice.log"), "header\norder forward: sha256 " + "a".repeat(64) + "\norder reversed: sha256 " + "a".repeat(64) + "\n");
  w(path.join(dir, "r/read_1.txt"), "grace-sched: 1 queued\nvalue 1.5\ngrace-sched: 1 done 3 s\n");
  w(path.join(dir, "r/read_2.txt"), "grace-sched: 2 queued\ngrace-sched: 2 waits\nvalue 1.5\ngrace-sched: 2 done 4 s\n");
  w(path.join(dir, "r/read_3.txt"), "grace-sched: 3 queued\nvalue 1.6\n");
  w(path.join(dir, "r/ci.log"), "III-rate (fma): NOT REPRODUCED\nIII-rate (default): REPRODUCED (byte-equal to the record)\n");
  const pl = (p, at = null) => ({ place: { repo: "R/T", commit: "f".repeat(40), path: p, ...(at ? { at } : {}) } });
  const S = (...gs) => ({ grounds: gs });
  const rep = (p, at, how = "replay: x") => ({ role: "run", ref: pl(p, at), how });
  assert.equal(replayOf(S(rep("r/twice.log")), dir).length, 1);
  assert.equal(replayOf(S(rep("r/twice.log", "line 1")), dir).length, 0); // the lines named hold no digest twice
  assert.equal(replayOf(S(rep("r/twice.log", null, "the run's results")), dir).length, 0); // not marked replay
  assert.equal(replayOf(S(rep("r/read_1.txt"), rep("r/read_2.txt")), dir).length, 1);
  assert.equal(replayOf(S(rep("r/read_1.txt"), rep("r/read_3.txt")), dir).length, 0);
  assert.equal(replayOf(S(rep("r/ci.log", "line 1")), dir).length, 0); // NOT REPRODUCED is no replay
  assert.equal(replayOf(S(rep("r/ci.log", "line 2")), dir).length, 1);
  const D = (replayed) => ({ claim: { id: "p.comp.c_1", says: "A run.", class: "computed", against: [], strength: "measured", ownProofOrRun: true }, proof: { theorems: [], ruled: [] }, evidence: [], derivations: 2, ties: { theorems: [], records: [], derivations: [], against: [], other: 0, background: 0 }, replayed });
  assert.equal(weighLeg(D([])).colour, "amber");
  const r = weighLeg(D(replayOf(S(rep("r/read_1.txt"), rep("r/read_2.txt")), dir)));
  assert.equal(r.colour, "replayed"); assert.match(r.why, /^replayed, outputs equal: r\/read_1\.txt = r\/read_2\.txt; otherwise amber/);
  assert.ok(ORDER2.indexOf("replayed") > ORDER2.indexOf("amber") && ORDER2.indexOf("replayed") < ORDER2.indexOf("thick green"));
  assert.equal(LEG_STYLE2.replayed.rag, "P"); assert.ok(RAG.P && RAG_TINT.P);
});

// ------------------------------------------------------------------ owed tests: --paper's test line and tag, --owed
import { texFields, whenFields, comparedRead, collectTests, buildOwed, renderOwed, draftOwed, tagOf } from "./owed.mjs";

test("owed tests: the fields of a LaTeX result, the labelled sentences of a test's when, a compared prediction's read, the tags", () => {
  const tex = ["\\begin{prediction}[5.1 (Ratio)] \\mkopen{}", "% {#pred:5.1} test: x", "\\emph{Number:} $33.3610$ \\\\", "\\emph{Decided by:} the first result at 0.5 \\% \\\\", "\\emph{Killed by:} that result more than three sigma from $33.3610$; or \\mbox{$4.8 \\times 10^{-73}$}", "\\end{prediction}"];
  const F = texFields(tex, 1);
  assert.equal(F.Number, "33.3610"); assert.equal(F["Decided by"], "the first result at 0.5 %"); assert.equal(F["Killed by"], "that result more than three sigma from 33.3610; or 4.8 × 10^-73");
  assert.deepEqual(whenFields("WHAT: a. CONFIRMS: b, c. KILLS: d. DECIDED BY: e. REGISTERED: not registered. Stated in x."), { WHAT: "a", CONFIRMS: "b, c", KILLS: "d", "DECIDED BY": "e", REGISTERED: "not registered" });
  assert.equal(comparedRead({ "As registered or reported": "missed, on the high side", Measured: "1" }).tag, "test read: missed");
  assert.equal(comparedRead({ "As registered or reported": "worked by hand after the measurement" }).tag, "test read: met (after the data)");
  assert.equal(comparedRead({ "As registered or reported": "inside the range" }).tag, "test read: met");
  assert.equal(comparedRead({}), null);
  assert.equal(tagOf("open"), "test open"); assert.equal(tagOf("registered"), "test registered"); assert.equal(tagOf("read: met"), "test read: met");
});

test("owed tests: --paper keeps every colour (an owed test is never a tie) and prints the test line and tag; --owed groups math, computation, measurement with what rests on each; a draft's sorry outside the root is owed unless proved under its name", () => {
  const dir = path.join(root, "owed-tree"), fwd = path.join(dir, "study", "forward");
  const W = (p, t) => w(path.join(dir, p), t);
  W("lean/CIRISHolon.lean", "import CIRISHolon.Walk\nimport CIRISHolon.Done\n");
  W("lean/CIRISHolon/Walk.lean", "namespace CIRISHolon.Walk\n\ntheorem top_speed : 1 = 1 := rfl\n\nend CIRISHolon.Walk\n");
  W("lean/CIRISHolon/Done.lean", "namespace CIRISHolon.Done\n\ntheorem settled : 1 = 1 := rfl\n\nend CIRISHolon.Done\n");
  W("lean/CIRISHolon/Draft.lean", "namespace CIRISHolon.Draft\n\ntheorem owed_one : 1 = 2 := by\n  sorry\n\ntheorem settled : 1 = 1 := by\n  sorry\n\ndef helper : Nat := sorry\n\nend CIRISHolon.Draft\n");
  W("paper.md", [
    "**Theorem 2.1 (Top speed).** ✓ One cell a frame.", "<!-- {#thm:2.1} lean: Walk.top_speed -->", "",
    "**Identification 3.1 (Speed is light).** ○ The top speed is light's.", "<!-- {#id:3.1} uses: thm:2.1; test: the cone -->", "",
    "**Identification 3.2 (Thirds).** ○ Thirds are charge.", "<!-- {#id:3.2} uses: thm:2.1; test: the current -->", "",
    "**Prediction 5.1 (Ratio).** ○ The ratio is 33.", "<!-- {#pred:5.1} uses: id:3.1; test: a measurement -->", "",
    "**Computation C.1 (Run).** ◇ A run.", "<!-- {#comp:C.1} run: r/RUN_RESULTS.md -->", "",
  ].join("\n"));
  W("r/RUN_RESULTS.md", "# run\n");
  const P = (p, at) => ({ place: { repo: "R/T", commit: "f".repeat(40), path: p, at } });
  const S = (id, kind, label, grounds, extra = {}) => ({ spec: "ciris/study/0", type: "statement", id, author: "t", held: "reported", kind, says: id, about: { what: "model", name: id }, when: "fixture", grounds: [{ role: "source", ref: P("paper.md", "line 1") }, ...grounds], native: { id, label }, ...extra });
  const on = (id, how) => ({ role: "rests_on", ref: { record: id }, ...(how ? { how } : {}) });
  const T = (id, label, when, grounds = []) => S(id, "question", label, grounds, { strength: "open", when });
  const L1 = (from, to) => ({ spec: "ciris/study/0", type: "link", id: `${from}.tests`, author: "t", from: { record: from }, relation: "tests", to: { record: to }, because: "b" });
  const base = [
    S("paper.clean.thm.2_1", "proof", "proved and checked; class: derived and checked", [{ role: "proof", ref: P("lean/CIRISHolon/Walk.lean", "top_speed, line 3") }], { strength: "proved" }),
    S("paper.clean.id.3_1", "conclusion", "open; class: identification", [on("paper.clean.thm.2_1")], { strength: "wager" }),
    S("paper.clean.id.3_2", "conclusion", "open; class: identification", [on("paper.clean.thm.2_1")], { strength: "wager" }),
    S("paper.clean.pred.5_1", "conclusion", "open; class: prediction", [on("paper.clean.id.3_1")], { strength: "open" }),
    S("paper.clean.comp.c_1", "fact", "computed; class: computed", [{ role: "run", ref: P("r/RUN_RESULTS.md", "the results document") }], { strength: "measured" }),
  ];
  const tests = [
    T("paper.clean.test.id_3_1", "owed test; group: computation; state: registered", "WHAT: the cone on every species. CONFIRMS: one cone. KILLS: two cones. DECIDED BY: a run. REGISTERED: CONE (frozen). Stated in paper.md.", [on("paper.clean.thm.2_1", "done: Theorem 2.1, the proved half"), { role: "source", ref: P("CONE_STAKE.md", "head"), how: "registered: CONE_STAKE, frozen 2026-12-01 at ffffffff; not read" }]),
    T("paper.clean.test.id_3_2", "owed test; group: math, computation; state: open", "WHAT: the current. CONFIRMS: conserved. KILLS: not conserved. DECIDED BY: a proof. REGISTERED: not registered.", [{ role: "mentions", ref: P("paper.md", "line 4"), how: "slot: lean/CIRISHolon/Current.lean is not in this tree" },
      { role: "proof", ref: P("lean/CIRISHolon/Walk.lean", "top_speed, line 3"), how: "done: Walk.law_a, the local law (ledger X: derived, NARROWER)" },
      { role: "proof", ref: P("lean/CIRISHolon/Walk.lean", "top_speed, line 3"), how: "done: Walk.law_b, the local law (ledger X: derived, NARROWER)" },
      { role: "mentions", ref: P("paper.md", "line 4"), how: "owed: the interacting walk's current" }]),
    T("paper.clean.test.pred_5_1", "owed test; group: measurement; state: open", "WHAT: the value 33. CONFIRMS: 33 found. KILLS: three sigma off. DECIDED BY: the first result at 0.5 %. REGISTERED: not registered."),
    // an owed part of a computation whose done half is a proof: tied, it would lend the computation a checked theorem
    T("paper.clean.test.comp_c_1.owed", "owed test; group: math; state: open", "WHAT: prove the rest. CONFIRMS: proved. KILLS: refuted. DECIDED BY: a proof. REGISTERED: not registered.", [{ role: "proof", ref: P("lean/CIRISHolon/Walk.lean", "top_speed, line 3"), how: "done: the half proved" }]),
    L1("paper.clean.test.comp_c_1.owed", "paper.clean.comp.c_1"),
    L1("paper.clean.test.id_3_1", "paper.clean.id.3_1"), L1("paper.clean.test.id_3_2", "paper.clean.id.3_2"), L1("paper.clean.test.pred_5_1", "paper.clean.pred.5_1"),
  ];
  const colours = (recs) => {
    fs.rmSync(path.join(fwd, "paper.clean"), { recursive: true, force: true });
    for (const r of recs) w(path.join(fwd, "paper.clean", "records", r.id + ".json"), JSON.stringify(r));
    const L = load({ store: field, tree: dir, config, forward: fwd });
    return { L, V: buildPaperColours({ C: buildClusters3(L.m, config.clusters || {}), m: L.m, tree: dir, forward: fwd, config, paper: path.join(dir, "paper.md") }) };
  };
  const before = colours(base).V, { V, L } = colours([...base, ...tests]);
  for (const r of before.rows) { const a = V.rows.find((x) => x.label === r.label); assert.equal(`${a.colour} ${a.identified}`, `${r.colour} ${r.identified}`, r.label); }
  const row = (l) => V.rows.find((r) => r.label === l);
  assert.equal(row("id:3.1").colour, "thick green"); assert.equal(row("id:3.1").identified, true);
  assert.equal(row("id:3.1").testTag, "test registered"); assert.equal(row("id:3.2").testTag, "test open"); assert.equal(row("pred:5.1").testTag, "test open");
  assert.equal(row("thm:2.1").testTag, null);
  const out = renderPaperColours(V).join("\n");
  assert.match(out, /thick green, id \[test registered\] paper\.clean\.id\.3_1/);
  assert.match(out, /test owed: the cone on every species; decided by a run; confirmed by one cone; killed by two cones; registered: CONE_STAKE, frozen 2026-12-01 at ffffffff; not read; done so far: Theorem 2\.1, the proved half/);
  assert.match(out, /done so far: Walk\.law_a, Walk\.law_b: the local law \(ledger X: derived, NARROWER\); still owed: the interacting walk's current; waiting: lean\/CIRISHolon\/Current\.lean is not in this tree/);
  assert.equal(row("id:3.2").colour, before.rows.find((r) => r.label === "id:3.2").colour); // a test's done proofs lend the reading nothing
  assert.equal(row("comp:C.1").colour, "amber"); // tied, the owed test's proof would have made it thick green
  assert.equal(collectTests(L.m._g.rec).length, 4);
  const O = buildOwed({ recs: L.m._g.rec, paper: path.join(dir, "paper.md"), tree: dir });
  const ids = (g) => O.groups.find((x) => x.group === g).tests.map((t) => t.id);
  assert.deepEqual(ids("math"), ["paper.clean.test.comp_c_1.owed", "paper.clean.test.id_3_2"]);
  assert.deepEqual(ids("computation"), ["paper.clean.test.id_3_1", "paper.clean.test.id_3_2"]);
  assert.deepEqual(ids("measurement"), ["paper.clean.test.pred_5_1"]);
  assert.deepEqual(O.tests.find((t) => t.id === "paper.clean.test.id_3_1").restsOn, ["pred:5.1"]);
  assert.deepEqual(O.drafts.map((d) => `${d.name} ${d.provedIn.join(",")}`), ["owed_one ", "settled Done"]);
  const txt = renderOwed(O).join("\n");
  assert.match(txt, /owed: 2 math, 2 computation, 1 measurement/);
  assert.match(txt, /COMPUTATION \(a run on the engine, registered or not\): 2; 1 registered, 1 not registered/);
  assert.match(txt, /rests on it: id:3\.1, pred:5\.1/);
  assert.match(txt, /lean\/CIRISHolon\/Draft\.lean: 2 with sorry; 1 owed: owed_one; proved elsewhere: settled \(Done\)/);
  assert.equal(draftOwed(dir).length, 2);
});

test("paper_land: a paper is landed only when its appendices and its records name clean commits, in the history, that hold its body", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "paper-land-fixture-"));
  const gg = (...a) => execFileSync("git", a, { cwd: dir, encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }).trim();
  gg("init", "-q"); gg("config", "user.email", "t@example.invalid"); gg("config", "user.name", "t"); gg("config", "commit.gpgsign", "false");
  const put = (rel, text) => { fs.mkdirSync(path.dirname(path.join(dir, rel)), { recursive: true }); fs.writeFileSync(path.join(dir, rel), text); };
  const commit = (m) => { gg("add", "-A"); gg("commit", "-q", "-m", m); return gg("rev-parse", "HEAD"); };
  const tex = (body, hash, dirty = false) => [body, "% APPENDICES F, C, P, D: generated by the tool, pasted unedited between these two lines",
    `\\textit{Appendices F, C, P and D are generated at repository commit \\texttt{${hash}}${dirty ? " (with changes not committed)" : ""}, the archived snapshot this paper cites.}`, "a row", "% END OF GENERATED APPENDICES", "the afterword", ""].join("\n");
  const md = (body, hash) => [body, "", "## Appendix F. Formal verification", "", `*Appendices F, C, P and D are generated by \`the tool\` at repository commit \`${hash}\`, the archived snapshot this paper cites.*`, "", "| a row |", ""].join("\n");
  const rec = (c) => JSON.stringify({ id: "r1", grounds: [{ ref: { place: { repo: "x/y", commit: c, path: "p/paper.tex", at: "line 1" } } }] }, null, 1);
  const at = (rev, papers = ["p/paper.tex"]) => { const r = checkLanded({ cwd: dir, papers, rev, records: "recs" }); return { ...r, text: r.lines.join("\n") }; };

  // the text functions
  assert.deepEqual([regionOf(tex("b", "x")).start, regionOf(tex("b", "x")).end], [2, 4]);
  assert.equal(spliceAppendix(tex("b", "x"), "NEW1\nNEW2\n"), ["b", tex("b", "x").split("\n")[1], "NEW1", "NEW2", "% END OF GENERATED APPENDICES", "the afterword", ""].join("\n"));
  assert.equal(bodyOf(tex("b", "x")), bodyOf(tex("b", "y", true)));
  assert.equal(spliceAppendix(md("b", "x"), "## Appendix F. Formal verification\nNEW"), "b\n\n## Appendix F. Formal verification\nNEW\n"); // markdown: from the heading to the end, the last newline kept
  assert.match(regionOf("no markers").why, /no single generated region/);
  assert.throws(() => spliceAppendix("no markers", "x"), /no single generated region/);
  assert.deepEqual(stampOf(tex("b", "abcdef123456", true)), { commits: ["abcdef123456"], commit: "abcdef123456", dirty: true, found: 1 });
  assert.equal(stampOf(md("b", "abcdef123456")).commit, "abcdef123456");
  assert.equal(stampOf(tex("b", "unknown")).commit, null);

  // the order that lands: the body, the records at the body's commit, the appendices at the records' commit
  put("p/paper.tex", tex("body one", "unknown")); put("p/outline.md", md("outline one", "unknown")); put("other.txt", "a");
  const h1 = commit("the bodies");
  put("recs/r1.json", rec(h1));
  const h2 = commit("the records, at the bodies' commit"), n2 = h2.slice(0, 12);
  assert.equal(at(h2).ok, false); assert.match(at(h2).text, /FAIL the appendices name unknown/);
  put("p/paper.tex", tex("body one", n2)); put("p/outline.md", md("outline one", n2));
  const h3 = commit("the appendices, at the records' commit");
  const R3 = at(h3, ["p/paper.tex", "p/outline.md"]);
  assert.equal(R3.ok, true, R3.text); assert.deepEqual(R3.commits, { "p/paper.tex": n2, "p/outline.md": n2 });
  assert.match(R3.text, /ok   p\/paper\.tex: 1 records cite the paper at [0-9a-f]{12}, where the body is this body/);
  assert.match(R3.text, /ok   p\/outline\.md: between it and [0-9a-f]+ only the papers differ \(2 files\)/);
  // one paper checked alone: the other paper's file is a file other than the paper
  assert.equal(at(h3).ok, false); assert.match(at(h3).text, /files other than the papers differ between [0-9a-f]{12} and [0-9a-f]+: p\/outline\.md/);

  // what does not land
  put("other.txt", "b"); const h4 = commit("another file moves");
  assert.equal(at(h4, ["p/paper.tex", "p/outline.md"]).ok, false); assert.match(at(h4, ["p/paper.tex", "p/outline.md"]).text, /files other than the papers differ .*: other\.txt/);
  put("other.txt", "a"); put("p/paper.tex", tex("body two", n2)); const h5 = commit("the body moves after the appendices");
  const R5 = at(h5, ["p/paper.tex", "p/outline.md"]);
  assert.match(R5.text, /FAIL p\/paper\.tex: the body outside the generated lines changed after/);
  assert.match(R5.text, /FAIL p\/paper\.tex: 1 citations in the records name [0-9a-f]{12}, where the paper's body is not this body/);
  assert.doesNotMatch(R5.text, /FAIL p\/outline\.md/);
  put("p/paper.tex", tex("body one", n2, true)); const h6 = commit("generated with changes not committed");
  assert.equal(at(h6, ["p/paper.tex", "p/outline.md"]).ok, false); assert.match(at(h6, ["p/paper.tex", "p/outline.md"]).text, /FAIL p\/paper\.tex: the appendices were generated with changes not committed/);
  // a squash leaves the named commit out of the history
  const main = gg("branch", "--show-current");
  gg("checkout", "-q", "-b", "side", h2); put("other.txt", "side"); const hs = commit("a commit of a branch that was squashed");
  gg("checkout", "-q", main);
  put("p/paper.tex", tex("body one", hs.slice(0, 12))); const h7 = commit("names a commit outside the history");
  assert.match(at(h7, ["p/paper.tex", "p/outline.md"]).text, /FAIL p\/paper\.tex: it is not in the history of [0-9a-f]+ \(merged by squash, or never merged\)/);
  assert.match(at("nope").text, /FAIL no commit nope/);
  fs.rmSync(dir, { recursive: true, force: true });
});

test("paper_land: landing rehearses, commits the records alone, then the appendices at the records' commit; it refuses a tree with changes, a gate that fails, failing records and a result that is not solid", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "paper-land-fixture-"));
  const gg = (...a) => execFileSync("git", a, { cwd: dir, encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }).trim();
  gg("init", "-q"); gg("config", "user.email", "t@example.invalid"); gg("config", "user.name", "t"); gg("config", "commit.gpgsign", "false");
  const put = (rel, text) => { fs.mkdirSync(path.dirname(path.join(dir, rel)), { recursive: true }); fs.writeFileSync(path.join(dir, rel), text); };
  // a stand-in generator: the appendices of any paper, stamped as the real one stamps them
  put("tools/evidence/graph.mjs", `import { execFileSync as x } from "node:child_process";
const g = (...a) => x("git", a, { encoding: "utf8" }).trim();
console.log("## Appendix F. Formal verification\\n\\n*Appendices F, C, P and D are generated at repository commit \\\`" + g("rev-parse", "HEAD").slice(0, 12) + "\\\`" + (g("status", "--porcelain", "--untracked-files=no") ? " (with changes not committed)" : "") + ", the archived snapshot this paper cites.*\\n\\n| a row |");
`);
  // stand-in statements steps: each writes one record citing HEAD, and reports
  const statements = (name, report) => { put(name, `c=$(git rev-parse HEAD)\nmkdir -p recs\nprintf '{"id":"r1","grounds":[{"ref":{"place":{"commit":"%s","path":"p/outline.md"}}}]}' "$c" > recs/r1.json\necho "${report}"\n`); return path.join(dir, name); };
  const good = statements("ok.sh", "1 records: 1 hold, 0 pending, 0 fail\nPAPER p/outline.md: 1 numbered results. 1 thick green.");
  const failing = statements("fail.sh", "1 records: 0 hold, 0 pending, 1 fail\nPAPER p/outline.md: 1 numbered results. 1 thick green.");
  const amber = statements("amber.sh", "1 records: 1 hold, 0 pending, 0 fail\nPAPER p/outline.md: 1 numbered results. 1 amber.");
  put("p/outline.md", "the body\n\n## Appendix F. Formal verification\n\nold rows\n");
  gg("add", "-A"); gg("commit", "-q", "-m", "the body");
  const h0 = gg("rev-parse", "HEAD"), said = [];
  const go = (script, gates = []) => land({ cwd: dir, papers: ["p/outline.md"], records: "recs", statements: script, gates, trailers: ["Signed-By: the test"], log: (l) => said.push(l) });

  assert.throws(() => go(failing), /1 records fail Study's checker/);
  assert.throws(() => go(amber), /results that are not solid: 1 numbered results\. 1 amber\./);
  assert.equal(gg("rev-parse", "HEAD"), h0); assert.equal(gg("status", "--porcelain"), ""); // refused: nothing committed, the records put back
  put("p/outline.md", "the body, moved\n\n## Appendix F. Formal verification\n\nold rows\n");
  assert.throws(() => go(good), /the tree holds changes not committed/);
  gg("checkout", "--", "p/outline.md");
  // a gate reads the papers as they would land: this one refuses the generated row, and the rehearsal commits nothing
  assert.throws(() => go(good, ["! grep -q 'a row' p/outline.md"]), /the gate `! grep -q 'a row' p\/outline\.md` refuses the papers as they would land/);
  assert.equal(gg("rev-parse", "HEAD"), h0); assert.equal(gg("status", "--porcelain"), "");
  assert.equal(fs.readFileSync(path.join(dir, "p/outline.md"), "utf8"), "the body\n\n## Appendix F. Formal verification\n\nold rows\n"); // the paper put back
  // the project's settings come from its config file, and the defaults stand without one
  assert.deepEqual(settingsOf(dir), { records: "study/forward/paper.clean/records", statements: "tools/evidence/paper_statements.sh", gates: [] });
  put("tools/evidence/config.json", JSON.stringify({ paper_land: { records: "recs", statements: "ok.sh", gates: ["grep -q 'a row' p/outline.md"] } }));
  gg("add", "-A"); gg("commit", "-q", "-m", "the project's settings");
  assert.deepEqual(settingsOf(dir), { records: "recs", statements: "ok.sh", gates: ["grep -q 'a row' p/outline.md"] });
  const h0b = gg("rev-parse", "HEAD");

  const R = land({ cwd: dir, papers: ["p/outline.md"], trailers: ["Signed-By: the test"], log: (l) => said.push(l) }); // records, statements and the gate from the config
  assert.equal(R.ok, true, R.lines.join("\n"));
  const [second, first] = gg("log", "-2", "--format=%H").split("\n"), n1 = first.slice(0, 12);
  assert.equal(gg("rev-parse", `${first}^`), h0b);
  assert.equal(gg("log", "-1", "--format=%s", first), `outline: Study records rebuilt at ${h0b.slice(0, 12)} (1 records: 1 hold, 0 pending, 0 fail)`);
  assert.equal(gg("log", "-1", "--format=%s", second), `outline: appendices regenerated at ${n1}, pasted unedited`);
  assert.match(gg("log", "-1", "--format=%B", first), /\n\nSigned-By: the test$/); assert.match(gg("log", "-1", "--format=%B", second), /\n\nSigned-By: the test$/);
  assert.deepEqual(gg("diff", "--name-only", h0b, first).split("\n"), ["recs/r1.json"]);     // the records alone
  assert.deepEqual(gg("diff", "--name-only", first, second).split("\n"), ["p/outline.md"]); // then the paper alone
  assert.equal(fs.readFileSync(path.join(dir, "p/outline.md"), "utf8"), `the body\n\n## Appendix F. Formal verification\n\n*Appendices F, C, P and D are generated at repository commit \`${n1}\`, the archived snapshot this paper cites.*\n\n| a row |\n`);
  assert.deepEqual(R.commits, { "p/outline.md": n1 });
  assert.equal(gg("status", "--porcelain"), "");
  assert.deepEqual(said.slice(-5), [`rehearsed at ${h0b.slice(0, 12)}: 1 paper, 1 gate passed`, "records: 1 records: 1 hold, 0 pending, 0 fail", "colours: 1 numbered results. 1 thick green.", `committed the records at ${n1}`, `committed the paper at ${second.slice(0, 12)}`]);
  fs.rmSync(dir, { recursive: true, force: true });
});
