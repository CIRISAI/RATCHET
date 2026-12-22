// A reader of CIRISStudy's own goal tracking, read only: Meta-Goal M-1, the mission, the mission's studies with their
// questions, answers so far and confidence as Study's code computed them, and the reports and statements under each.
// Sources (all written by Study's code): harness/studies.json (meta, missions, studies), docs/data/index.json (built,
// topics with conf and reports, report-level studies with their statements), harness/conclusions.json (answers),
// docs/data/history.json (each statement's steps), and docs/app.js for the words Study shows for each confidence.
// It runs none of Study's scripts. Below Study's levels (mission, study, round, finding, statement, confidence) this
// file also attaches our own forward experiments and plan tasks to Study's studies, by a rule printed with the view.
import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { taskIndex, taskOfUse } from "./task.mjs";

const read = (f) => (fs.existsSync(f) ? fs.readFileSync(f, "utf8") : null);
const json = (f) => { const t = read(f); return t ? JSON.parse(t) : null; };
const git = (dir, args) => { try { return execFileSync("git", ["-C", dir, ...args], { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }).trim(); } catch { return null; } };

// the folder above a store that holds Study's harness
export function studyRootOf(dir) {
  let d = path.resolve(dir);
  for (;;) {
    if (fs.existsSync(path.join(d, "harness", "studies.json"))) return d;
    const up = path.dirname(d);
    if (up === d) return null;
    d = up;
  }
}

// Study's words for a confidence, from its page code (const CONF = {...}); a fallback only if the page lacks it
const CONF_FALLBACK = { high: "high confidence", medium: "medium confidence", low: "low confidence", checking: "objection open", person: "needs a person", unread: "not read yet", drawn: "no answer yet" };
export function confWords(appJs) {
  const m = appJs ? /const CONF = \{([^\n]*)\};/.exec(appJs) : null;
  if (!m) return { ...CONF_FALLBACK };
  const out = {};
  for (const x of m[1].matchAll(/(\w+):\s*\["([^"]+)"/g)) out[x[1]] = x[2];
  return Object.keys(out).length ? out : { ...CONF_FALLBACK };
}

// Study's answer sentence for a study, as its page builds it (app.js answer()): a drawn conclusion, else the state
export function answerOf(T, reportsById, conclusion) {
  if (conclusion && conclusion.answer) return { text: conclusion.answer, drawn: true, status: conclusion.status || null };
  if (T.conf === "drawn") return { text: "The reports have been read. The answer hasn't been drawn yet.", drawn: false };
  const reports = T.reports || [];
  const toRead = reports.filter((id) => { const s = reportsById.get(id); return s && !(s.says || []).length && !s.read; }).length;
  if (toRead < reports.length) return { text: `No answer yet. ${toRead} of ${reports.length} reports ${toRead === 1 ? "is" : "are"} still to be read.`, drawn: false };
  return { text: `Not read yet. ${reports.length} reports are waiting.`, drawn: false };
}

export function readStudy(root, missionId, { treeForHarvest = null } = {}) {
  if (!root) return null;
  const plan = json(path.join(root, "harness", "studies.json"));
  const index = json(path.join(root, "docs", "data", "index.json"));
  if (!plan || !index) return null;
  const conclusions = json(path.join(root, "harness", "conclusions.json")) || {};
  const history = json(path.join(root, "docs", "data", "history.json")) || {};
  const words = confWords(read(path.join(root, "docs", "app.js")));
  const missionPlan = (plan.missions || []).find((m) => m.id === missionId);
  const missionIx = (index.missions || []).find((m) => m.id === missionId) || {};
  if (!missionPlan) return { root, missing: `no mission "${missionId}" in harness/studies.json` };
  const reportsById = new Map((index.studies || []).map((s) => [s.id, s]));
  const topics = new Map((index.topics || []).map((t) => [t.id, t]));
  const studies = (plan.studies || []).filter((s) => s.mission === missionId).map((s) => {
    const T = topics.get(s.id) || { ...s, reports: [], conf: "unread" };
    const reps = (T.reports || []).map((id) => reportsById.get(id)).filter(Boolean);
    const says = reps.flatMap((r) => r.says || []);
    const byConf = {}; for (const x of says) byConf[x.conf || "none"] = (byConf[x.conf || "none"] || 0) + 1;
    const steps = says.reduce((n, x) => n + (history[x.id] && history[x.id].past ? history[x.id].past.length : 0), 0);
    const c = conclusions[s.id] || null;
    const ans = answerOf(T, reportsById, c);
    return { id: s.id, asks: s.asks, from: s.from || [], field: s.field, page: s.page || null, code: s.code || null,
      reports: (T.reports || []).length, reportsRead: reps.filter((r) => (r.says || []).length || r.read).length,
      statements: says.length, byConf, steps, rounds: (T.rounds || []).length,
      conf: T.conf || "unread", confWords: words[T.conf] || T.conf, answer: ans.text, answerDrawn: ans.drawn, status: ans.status || null,
      to: T.to || null, since: T.since || null };
  });
  const at = missionIx.at || null;
  const atTime = at && treeForHarvest ? git(treeForHarvest, ["log", "-1", "--format=%cI", at]) : null;
  return {
    root, commit: git(root, ["rev-parse", "--short", "HEAD"]), built: index.built || null,
    meta: plan.meta || index.meta || null,
    mission: { ...missionPlan, at, atTime },
    studies, words,
    files: { studies: "harness/studies.json", index: "docs/data/index.json", conclusions: "harness/conclusions.json", history: "docs/data/history.json" },
  };
}

// ------------------------------------------------------------------ our layer under Study's studies

// a dotted report id or folder belongs to a study when it is one of its "from" prefixes or lies under one
export const underFrom = (dotted, from) => from.some((f) => dotted === f || dotted.startsWith(f + "."));
// a path's campaign folder as Study names reports: its directories joined by dots (conformance/unify/X.md -> conformance.unify)
export const folderOf = (p) => { const parts = String(p).replace(/^\.?\//, "").split("/"); parts.pop(); return parts.join(".").toLowerCase(); };

// every record id and every path a record names, by walking it
function refsOf(r) {
  const ids = [], paths = [];
  const walk = (x, k) => {
    if (x == null) return;
    if (typeof x === "string") {
      if (k === "record" || k === "statement") ids.push(x);
      else if (k === "at" || k === "path") { const tok = x.trim().split(/\s+/).pop(); if (tok.includes("/")) paths.push(tok); }
      return;
    }
    if (Array.isArray(x)) { for (const y of x) walk(y, k); return; }
    if (typeof x === "object") for (const [kk, v] of Object.entries(x)) if (!kk.startsWith("_")) walk(v, kk);
  };
  walk(r, null);
  return { ids, paths };
}

export const ATTACH_RULE = "a forward experiment goes under the Study study whose \"from\" lists hold the most of what its records name: harvested records it cites (by report id) and files it names (by campaign folder, conformance/unify -> conformance.unify, engine/kernel -> engine); ties go to the earlier study in Study's order; one that names nothing under any study goes by its own name read as a folder (unify.* -> conformance.unify); one that fits neither under any study is listed as fitting none";

// forward experiments attached to Study's studies; S may be null (then nothing attaches)
export function attachExperiments(m, S) {
  const byExp = new Map();
  for (const r of m._g.rec.values()) if (r._experiment) { if (!byExp.has(r._experiment)) byExp.set(r._experiment, []); byExp.get(r._experiment).push(r); }
  const studies = S && S.studies ? S.studies : [];
  const out = [];
  for (const [e, recs] of [...byExp].sort((a, b) => a[0].localeCompare(b[0]))) {
    const votes = new Map(studies.map((s) => [s.id, { cites: 0, files: 0 }]));
    const folders = new Map();
    for (const r of recs) {
      const { ids, paths } = refsOf(r);
      for (const id of ids) { const h = m._g.rec.get(id); if (!h || h._experiment || id.startsWith(e + ".")) continue; for (const s of studies) if (underFrom(id, s.from)) votes.get(s.id).cites++; }
      for (const p of paths) { const f = folderOf(p); if (!f) continue; folders.set(f, (folders.get(f) || 0) + 1); for (const s of studies) if (underFrom(f, s.from)) votes.get(s.id).files++; }
    }
    const ranked = studies.map((s) => ({ id: s.id, n: votes.get(s.id).cites + votes.get(s.id).files, ...votes.get(s.id) })).filter((x) => x.n > 0).sort((a, b) => b.n - a.n);
    // nothing named under any study: the experiment's own name read as a campaign folder (unify.hand8.land -> a study
    // whose "from" ends in .unify)
    if (!ranked.length) { const seg = e.replace(/^harvest\./, "").split(".")[0]; const s = studies.find((x) => x.from.some((f) => f === seg || f.endsWith("." + seg))); if (s) ranked.push({ id: s.id, n: 0, cites: 0, files: 0, byName: seg }); }
    const top = ranked[0] || null;
    const folder = [...folders].sort((a, b) => b[1] - a[1])[0];
    const found = recs.map((r) => r.found).filter(Boolean).sort();
    out.push({ id: e, study: top ? top.id : null, votes: ranked, records: recs.length, statements: recs.filter((r) => r.type === "statement").length,
      folder: folder ? folder[0] : null, found: found.length ? { first: found[0], last: found[found.length - 1] } : null,
      tasks: [...new Set(recs.filter((r) => r.type === "use").map(taskOfUse).filter(Boolean))].sort(), recs });
  }
  return out;
}

export const TASK_RULE = "a task goes under the study of its forward plan (the experiment most of whose uses name it); else under the study holding most of the statements tied to it by a use (harvested ones by report id, forward ones by their experiment's study); else under the study that holds its milestone's paper";

// the Study study a task falls under, with the reason in words
export function studyOfTask(m, t, exps, S, { papersStudy = null, TI = null } = {}) {
  const studies = S && S.studies ? S.studies : [];
  if (!studies.length) return null;
  const ti = TI || taskIndex(m);
  const x = ti.T.get(t);
  const expStudy = new Map(exps.map((e) => [e.id, e]));
  if (x) {
    const plans = [...x.experiments].map((e) => expStudy.get(e)).filter((e) => e && e.study);
    if (plans.length) { const e = plans[0]; return { id: e.study, by: `its forward plan ${e.id}`, plan: e.id }; }
    const n = new Map();
    for (const sid of x.direct) {
      const r = m._g.rec.get(sid);
      const s = r && r._experiment ? (expStudy.get(r._experiment) || {}).study : studies.find((st) => underFrom(sid, st.from));
      const k = typeof s === "string" ? s : s ? s.id : null;
      if (k) n.set(k, (n.get(k) || 0) + 1);
    }
    const best = [...n].sort((a, b) => b[1] - a[1] || studies.findIndex((s) => s.id === a[0]) - studies.findIndex((s) => s.id === b[0]))[0];
    if (best) return { id: best[0], by: `${best[1]} of the ${x.direct.size} statements tied to it by a use` };
  }
  if (papersStudy) return { id: papersStudy, by: "its milestone's paper" };
  return null;
}

// work in the forward store newer than Study's last harvest of the mission: records found after the commit Study read
export function sinceHarvest(exps, S) {
  const t = S && S.mission && S.mission.atTime ? Date.parse(S.mission.atTime) : null;
  if (!t) return { at: S && S.mission ? S.mission.at : null, atTime: null, experiments: [] };
  const list = [];
  for (const e of exps) {
    const newer = e.recs.filter((r) => r.found && Date.parse(r.found) > t);
    if (newer.length) list.push({ id: e.id, study: e.study, newer: newer.length, records: e.records, last: newer.map((r) => r.found).sort().pop() });
  }
  return { at: S.mission.at, atTime: S.mission.atTime, experiments: list };
}
