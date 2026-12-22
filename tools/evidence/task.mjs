// Everything tied to one task, by level: claim, proof, evidence, experiments. A task with no steelman claim still shows
// its forward statements: a forward experiment whose use records name the task brings all its records. A stake that is
// not frozen (no comparison and no run ground on record) is "planned, not run"; the misfits its stake registers are ties
// to lessons. A tie is where to read, not a finding; met is "at most"; nothing here says a question is answered.
import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { theoremOf } from "./graph.mjs";
import { leanIndex } from "./clusters.mjs";

const uniq = (a) => [...new Set(a)];
const uniqBy = (a, k) => { const seen = new Set(); return a.filter((x) => { const v = k(x); if (seen.has(v)) return false; seen.add(v); return true; }); };
const cut = (s, n = 110) => { s = String(s ?? "").replace(/\s+/g, " "); return s.length > n ? s.slice(0, n - 1) + "…" : s; };
export const taskOfUse = (u) => { const m = /(?:GANTT(?:\.md)?\s+)?([A-Z]\d+[a-z]?)\b/.exec(String(u.task || "")); return m ? m[1] : null; };

// task -> { uses, statements (direct by use), experiments (forward plans whose every use names it) }
export function taskIndex(m) {
  const T = new Map();
  const get = (t) => { if (!T.has(t)) T.set(t, { uses: [], direct: new Set(), experiments: new Set() }); return T.get(t); };
  for (const r of m._g.rec.values()) if (r.type === "use") { const t = taskOfUse(r); if (!t) continue; const x = get(t); x.uses.push(r); if (r.statement) x.direct.add(r.statement.record); if (r._experiment) x.experiments.add(r._experiment); }
  const byExp = new Map();
  for (const r of m._g.rec.values()) if (r._experiment) { if (!byExp.has(r._experiment)) byExp.set(r._experiment, []); byExp.get(r._experiment).push(r); }
  // a forward experiment is a plan for a task when most of the uses it writes name that task (it also ties older
  // statements to neighbouring tasks); only then do its own statements count as the plan's (a store of re-ties or
  // claims that serves many tasks brings only its uses)
  for (const [t, x] of T) for (const e of [...x.experiments]) { const us = (byExp.get(e) || []).filter((r) => r.type === "use").map(taskOfUse); const mine = us.filter((u) => u === t).length; if (mine * 2 <= us.length) x.experiments.delete(e); }
  return { T, byExp };
}

// statements tied to a task: by a use, and every statement of a forward experiment whose uses name it
export function tiedStatements(m, t, TI = taskIndex(m)) {
  const x = TI.T.get(t); if (!x) return { direct: [], viaExperiment: [], experiments: [] };
  const via = [];
  const own = [];
  for (const e of x.experiments) for (const r of TI.byExp.get(e) || []) if (r.type === "statement") { own.push(r.id); if (!x.direct.has(r.id)) via.push(r.id); }
  const ownSet = new Set(own);
  return { direct: [...x.direct], viaExperiment: uniq(via), planOwn: uniq(own), older: [...x.direct].filter((id) => !ownSet.has(id)), experiments: [...x.experiments], uses: x.uses };
}

// a theorem from a place ref: the name in `at` ("theorem NAME" or a leading name), else the declaration at or above the
// line number in the tree's file, else the record id's last segment; says what was tried when all three fail
export function resolveTheorem(place, tree, lx, recordId = null) {
  const tried = [];
  const file = path.basename(place.path || "", ".lean");
  const byName = (theoremOf(place) || "").replace(/^theorem:/, "");
  if (byName) { tried.push(`the name ${byName} in "at"`); if (lx.where.has(byName)) return { theorem: byName, at: lx.where.get(byName), by: "name in at", tried }; }
  const ln = Number((/\bline\s+(\d+)/.exec(String(place.at || "")) || [])[1]);
  const full = path.join(tree, place.path || "");
  if (ln && fs.existsSync(full)) {
    tried.push(`the declaration at or above line ${ln} of ${place.path}`);
    const lines = fs.readFileSync(full, "utf8").split("\n");
    for (let i = Math.min(ln, lines.length) - 1; i >= Math.max(0, ln - 40); i--) { const m = /^\s*(?:private\s+|protected\s+)?(?:theorem|lemma)\s+([^\s:(\[{]+)/.exec(lines[i]); if (m) { const k = `${file}.${m[1].split(".").pop()}`; return { theorem: k, at: `${place.path}:${i + 1}`, by: "line number", tried }; } }
  } else if (ln) tried.push(`line ${ln} of ${place.path} (the file is not in the tree given)`);
  if (recordId) { const k = `${file}.${recordId.split(".").pop()}`; tried.push(`the record id's last segment, ${k}`); if (lx.where.has(k)) return { theorem: k, at: lx.where.get(k), by: "record id", tried }; }
  return { theorem: byName || null, at: null, by: null, tried };
}

// a link's end as written: a record id (marked when no store loaded holds it), a place, or a file digest
export function refLabel(ref, rec) {
  if (!ref) return "(no target)";
  if (ref.record) return rec && !rec.has(ref.record) ? `${ref.record} (not in the stores loaded)` : ref.record;
  if (ref.place) return `${ref.place.path}${ref.place.at ? ` (${ref.place.at})` : ""}`;
  if (ref.file) return `file sha-256:${String(ref.file.value || ref.file).slice(0, 12)}`;
  return JSON.stringify(ref);
}

// the misfit ids a stake registers, from its LESSONS REGISTERED section; a stake that calls itself blind is not opened
export const RELATIONAL_MISFITS = ["M-LONE-READ-FOR-A-JOINT", "M-READER-LEFT-OUT", "M-JOINT-NOT-MEASURED"];
const MID = /\bM-[A-Z0-9]+(?:-[A-Z0-9]+)*\b/g;
// the misfit registry: every M- id that is a row of the registry file
export function misfitRegistry(tree, cfg = {}) {
  const f = path.join(tree, cfg.misfits || "conformance/gravity/MISFITS.md");
  if (!fs.existsSync(f)) return null;
  const rows = new Map();
  fs.readFileSync(f, "utf8").split("\n").forEach((l, i) => { const m = /^\|\s*\**(M-[A-Z0-9]+(?:-[A-Z0-9]+)*)\**\s*\|([^|]*)\|?([^|]*)/.exec(l); if (m && !rows.has(m[1])) rows.set(m[1], { id: m[1], lesson: m[2].trim(), from: (m[3] || "").trim(), line: i + 1 }); });
  return { file: path.relative(tree, f), rows };
}
// the misfits a stake registers, found by content: every registry id in the stake, grouped under the heading it
// appears in; the relational three always reported as named with a discharge beside them when a line naming one also
// names a gate, rule, plant or discharge (a statement of the stake's, never a judgment that the discharge holds) and does not say "not discharged". A stake whose head says it is blind is not read.
export function lessonsOf(file, atCommit = null, registry = null) {
  let text = file && fs.existsSync(file) ? fs.readFileSync(file, "utf8") : null, from = "the tree";
  if (text == null && atCommit) { text = atCommit(); from = "its commit"; }
  if (text == null) return { file, missing: true, ids: [], relational: RELATIONAL_MISFITS.map((id) => ({ id, answered: null })) };
  const head15 = text.split("\n").slice(0, 15).join("\n");
  if (/\bblind\b|sealed (answers?|records?|envelopes?|values?|numbers?)/i.test(head15) || /\bSEALED\b|\bBLIND\b/.test(head15)) return { file, blind: true, ids: [], relational: RELATIONAL_MISFITS.map((id) => ({ id, answered: null })) };
  const known = (id) => !registry || registry.rows.has(id);
  const byHeading = new Map(), linesOf = new Map();
  let heading = "(before any heading)";
  for (const l of text.split("\n")) {
    const h = /^#+\s+(.*)/.exec(l); if (h) { heading = h[1].trim(); continue; }
    if (/(judged not to apply|do not apply|does not apply)/i.test(l)) continue;
    for (const id of uniq(l.match(MID) || [])) { if (!known(id)) continue; if (!byHeading.has(heading)) byHeading.set(heading, new Set()); byHeading.get(heading).add(id); if (!linesOf.has(id)) linesOf.set(id, []); linesOf.get(id).push(l); }
  }
  const ids = uniq([...byHeading.values()].flatMap((x) => [...x]));
  const notApplying = uniq([...text.matchAll(/(judged not to apply|do not apply|does not apply)[^\n]*/gi)].flatMap((m) => m[0].match(MID) || []));
  const answers = (id) => (linesOf.get(id) || []).some((l) => /\b(G\d+|P\d+|gate|rule|plant|planted|discharg\w*|answer\w*|stops?|staked|measured)\b/i.test(l) && !/not discharged|never asked|not measured here/i.test(l));
  return { file, from, ids, notApplying, groups: [...byHeading].map(([h, set]) => ({ heading: h, ids: [...set] })), relational: RELATIONAL_MISFITS.map((id) => ({ id, named: linesOf.has(id), answered: linesOf.has(id) ? answers(id) : false })) };
}

export function buildTask({ m, t, tree, config, legs = null }) {
  const cfg = { ...(config.clusters || {}), ...(config.task || {}) };
  const g = m._g, rec = g.rec;
  const TI = taskIndex(m);
  const ts = tiedStatements(m, t, TI);
  const all = uniq([...ts.direct, ...ts.viaExperiment]).filter((id) => rec.has(id));
  const cmpBy = new Map(), linkBy = new Map();
  for (const r of rec.values()) {
    if (r.type === "comparison" && r.statement) { if (!cmpBy.has(r.statement.record)) cmpBy.set(r.statement.record, []); cmpBy.get(r.statement.record).push(r); }
    if (r.type === "link") for (const e of [r.from && r.from.record, r.to && r.to.record]) if (e) { if (!linkBy.has(e)) linkBy.set(e, []); linkBy.get(e).push(r); }
  }
  const lx = leanIndex(tree, cfg);
  const roleOf = new Map(); for (const u of ts.uses || []) if (u.statement) roleOf.set(u.statement.record, u.role);
  const pre = cfg.claim_prefix || "";
  const item = (id) => { const s = rec.get(id); return { id, kind: s.kind || "statement", strength: s.strength || null, says: s.says, role: roleOf.get(id) || (s._experiment && ts.experiments.includes(s._experiment) ? `in ${s._experiment}` : null) }; };
  const level = { claim: [], proof: [], evidence: [], other: [] };
  for (const id of all) {
    const s = rec.get(id);
    const proof = (s.grounds || []).filter((x) => x.role === "proof" && x.ref && x.ref.place && /\.lean$/.test(x.ref.place.path || ""));
    const run = (s.grounds || []).some((x) => x.role === "run");
    if ((pre && id.startsWith(pre)) || ["question", "conclusion", "definition"].includes(s.kind)) level.claim.push(item(id));
    else if (proof.length || s.kind === "proof") level.proof.push({ ...item(id), theorems: uniqBy(proof.map((x) => { const r = resolveTheorem(x.ref.place, tree, lx, id); return { theorem: r.theorem, at: r.at, by: r.by, tried: r.tried, commit: x.ref.place.commit }; }), (t) => `${t.theorem}|${t.at}`) });
    else if (run || cmpBy.has(id) || s.strength === "measured") level.evidence.push({ ...item(id), comparisons: (cmpBy.get(id) || []).map((c) => ({ sealed: c.sealed, match: c.match || c.state, clause: c.clause })) });
    else level.other.push(item(id));
  }
  const links = uniq(all.flatMap((id) => (linkBy.get(id) || []).map((l) => `${refLabel(l.from, rec)} ${l.relation} ${refLabel(l.to, rec)}`)));
  // experiments: forward plans by their records; the stake from a choice statement's ground by place
  const reg = misfitRegistry(tree, cfg);
  const experiments = ts.experiments.map((e) => {
    const rs = TI.byExp.get(e) || [];
    const cmps = rs.filter((r) => r.type === "comparison");
    const runs = rs.some((r) => r.type === "statement" && (r.grounds || []).some((x) => x.role === "run"));
    const stakePlaces = rs.flatMap((r) => (r.grounds || []).map((x) => x.ref && x.ref.place).filter((p) => p && /STAKE|PREREG|PLAN/i.test(p.path || "")));
    const sp = stakePlaces[0] || null, stake = sp ? sp.path : null;
    const atCommit = sp && sp.commit ? () => { try { return execFileSync("git", ["-C", tree, "show", `${sp.commit}:${sp.path}`], { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }); } catch { return null; } } : null;
    const L = stake ? lessonsOf(path.join(tree, stake), atCommit, reg) : { ids: [], missing: true, relational: RELATIONAL_MISFITS.map((id) => ({ id, answered: null })) };
    const lessonUses = rs.filter((r) => r.type === "use" && r.role === "lesson").map((r) => r.statement && r.statement.record);
    const lessonStatements = rs.filter((r) => r.type === "statement" && r.kind === "lesson").map((r) => r.id);
    // what the record says a reviewer found about each relational misfit: a sentence of a record naming it with "not
    // discharged" (or repeated, refused), and rows of the experiment's NEEDS_ANOTHER_LOOK.tsv that name it
    const fwdRoot = m._g.fwd && m._g.fwd.root;
    const nal = fwdRoot && fs.existsSync(path.join(fwdRoot, e, cfg.needs_another_look || "NEEDS_ANOTHER_LOOK.tsv")) ? fs.readFileSync(path.join(fwdRoot, e, cfg.needs_another_look || "NEEDS_ANOTHER_LOOK.tsv"), "utf8").split("\n").slice(1).filter(Boolean) : [];
    const reviewers = Object.fromEntries(RELATIONAL_MISFITS.map((mid) => {
      // each record with the word its sentence uses ("vacuous", "not discharged", "refused", ...), printed as written
      const WORD = /not discharged|is repeated|repeats? it|repeated under|refused|not answered|cannot|vacuous|does not|fails?\b/i;
      const found = rs.map((r) => { const txt = `${r.says || ""} ${r.when || ""} ${r.because || ""} ${r.why || ""}`; const sen = txt.split(/(?<=[.;])\s+/).find((x) => x.includes(mid) && WORD.test(x) && !/chosen to answer|to answer M-|answers? M-/i.test(x)); return sen ? { id: r.id, word: WORD.exec(sen)[0].toLowerCase().replace(/^(is repeated|repeats? it|repeated under)$/, "repeated").replace(/^fail$/, "fails") } : null; }).filter(Boolean);
      const hits = found.map((x) => x.id);
      const words = [...new Set(found.map((x) => x.word))].map((w) => ({ word: w, records: found.filter((x) => x.word === w).map((x) => x.id) }));
      const rows = nal.filter((l) => l.includes(mid)).length;
      return [mid, { records: hits, words, nalRows: rows }];
    }));
    return { id: e, records: rs.length, kinds: Object.entries(rs.reduce((a, r) => { const k = r.type === "statement" ? r.kind : r.type; a[k] = (a[k] || 0) + 1; return a; }, {})).map(([k, n]) => `${n} ${k}`).join(", "),
      state: cmps.length || runs ? `run: ${cmps.length} comparisons (${cmps.filter((c) => c.sealed === "before").length} sealed before; ${cmps.filter((c) => c.match === "met").length} met at most, ${cmps.filter((c) => c.match === "missed").length} missed)` : "planned, not run",
      stake, lessons: L, lessonUses, lessonStatements, reviewers, needsAnotherLook: nal.length, firstFound: rs.map((r) => r.found || "").filter(Boolean).sort()[0] || "" };
  });
  // a later experiment for the same task supersedes an earlier: "<id>_2" after "<id>", else the later first record
  const later = (a, b) => { const na = Number((/_(\d+)$/.exec(a.id) || [])[1] || 1), nb = Number((/_(\d+)$/.exec(b.id) || [])[1] || 1); const base = (x) => x.id.replace(/_\d+$/, ""); return base(a) === base(b) ? nb - na : String(b.firstFound).localeCompare(String(a.firstFound)); };
  experiments.sort(later);
  for (let i = 1; i < experiments.length; i++) experiments[i].supersededBy = experiments[0].id;
  const legsHere = legs ? legs.legs.filter((l) => l.tasks.includes(t)).map((l) => ({ claim: l.claim, colour: l.colour, why: l.why })) : [];
  return { task: t, statements: all.length, direct: ts.direct.length, viaExperiment: ts.viaExperiment.length, planOwn: (ts.planOwn || []).length, older: (ts.older || []).length, uses: (ts.uses || []).length, legs: legsHere, level, links, experiments };
}

export function renderTask(q) {
  const L = [];
  L.push(`TASK ${q.task}: ${q.statements} statements tied: ${q.planOwn} the forward plan's own records, ${q.older} older statements it or others tie by a use; ${q.uses} uses. A tie is where to read, not a finding.`);
  const show = (title, xs, f, n = 8) => { L.push(`${title} (${xs.length})`); for (const x of xs.slice(0, n)) L.push(`  ${f(x)}`); if (xs.length > n) L.push(`  (+${xs.length - n} more; --json for all)`); };
  L.push("", "CLAIM");
  if (q.legs.length) for (const l of q.legs) L.push(`  leg ${l.claim}: ${l.colour} (${cut(l.why, 80)})`); else L.push("  no steelman claim is tied to this task");
  show("  statements of the claim level: questions, definitions, conclusions, claims", q.level.claim, (x) => `${x.id} [${x.kind}${x.role ? `; ${x.role}` : ""}] ${cut(x.says, 90)}`);
  L.push("", "PROOF");
  show("  theorems tied", q.level.proof, (x) => `${x.id}: ${x.theorems.map((t) => t.at ? `${t.theorem} at ${t.at}` : `${t.theorem || "a theorem"} not found (tried ${t.tried.join("; ")})`).join("; ") || "no Lean ground"}`);
  L.push("", "EVIDENCE (met is at most)");
  show("  statements with a run, a rule or a measurement", q.level.evidence, (x) => `${x.id} [${x.strength || x.kind}${x.role ? `; ${x.role}` : ""}]${x.comparisons.length ? ` rules: ${x.comparisons.map((c) => `${c.sealed}/${c.match}`).join(", ")}` : ""} ${cut(x.says, 70)}`);
  if (q.level.other.length) show("  other tied statements (choices, lessons, records of documents)", q.level.other, (x) => `${x.id} [${x.kind}${x.role ? `; ${x.role}` : ""}] ${cut(x.says, 80)}`, 6);
  show("  links", q.links, (x) => x, 6);
  L.push("", "EXPERIMENTS");
  if (!q.experiments.length) L.push("  no forward experiment names this task in its uses");
  for (const e of q.experiments) {
    L.push(`  ${e.id}${e.supersededBy ? ` (superseded by ${e.supersededBy})` : ""}: ${e.state}; ${e.records} records (${e.kinds})${e.needsAnotherLook ? `; ${e.needsAnotherLook} rows need another look` : ""}`);
    L.push(`    stake: ${e.stake || "none named by place in its records"}`);
    const ls = e.lessons;
    if (ls.blind) L.push("    lessons: the stake calls itself blind; not opened");
    else if (ls.missing) L.push("    lessons: stake not found in the tree given or at its commit");
    else {
      L.push(`    lessons the stake names (registry rows, read from ${ls.from}): ${ls.ids.length}${ls.notApplying.length ? `; judged not to apply: ${ls.notApplying.join(", ")}` : ""}`);
      for (const g of ls.groups.slice(0, 6)) L.push(`      under "${g.heading.slice(0, 60)}": ${g.ids.join(", ")}`);
      if (ls.groups.length > 6) L.push(`      (+${ls.groups.length - 6} more headings)`);
    }
    L.push("    the relational three (the tool cannot judge a discharge; it reports what the stake and the reviewers' records say):");
    for (const r of ls.relational) { const rv = e.reviewers ? e.reviewers[r.id] : { records: [], nalRows: 0 }; L.push(`      ${r.id}: ${r.answered === null ? "stake not read" : r.answered ? "named in the stake, with a discharge" : r.named ? "named in the stake, no discharge beside it" : "not named"}; reviewers: ${rv.records.length ? (rv.words || [{ word: "not discharged", records: rv.records }]).map((x) => `${x.word} (${x.records.length} record${x.records.length === 1 ? "" : "s"}: ${x.records.slice(0, 2).join(", ")}${x.records.length > 2 ? ", …" : ""})`).join("; ") : "no objection on record"}${rv.nalRows ? `; ${rv.nalRows} row(s) of NEEDS_ANOTHER_LOOK.tsv name it` : ""}`); }
    L.push(`    lesson records: ${e.lessonStatements.length} statements of kind lesson, ${e.lessonUses.length} uses as lesson`);
  }
  return L;
}
