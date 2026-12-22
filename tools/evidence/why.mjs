// WHY THIS WORK: six one-sentence lines, each with its source, that open a task's brief, its picture, the big picture
// and --goals --down <task>; then WHAT COUNTS, the three relational misfits with their discharges and the rule that
// statements on record are taken as generated. Lines 1 to 3 are Study's (M-1, the mission, the study the task falls
// under); 4 and 5 are the plan's words; 6 is computed from the plan's Requires columns.
import { misfitRegistry, RELATIONAL_MISFITS } from "./task.mjs";
import { cutClause } from "./brief.mjs";
import { studyOfTask } from "./study.mjs";
import { marks } from "./stages.mjs";

const uniq = (a) => [...new Set(a)];
const plain = (s) => String(s ?? "").replace(/\[([^\]]*)\]\([^)]*\)/g, "$1").replace(/\*\*?|`/g, "").replace(/\s+/g, " ").trim();
// the first sentence of a text (a full stop followed by a space and a capital, outside brackets)
export function firstSentence(s) {
  const t = plain(s); let d = 0;
  for (let i = 0; i < t.length - 2; i++) { const c = t[i]; if ("([".includes(c)) d++; else if (")]".includes(c)) d--; else if (c === "." && d === 0 && t[i + 1] === " " && /[A-Z`]/.test(t[i + 2])) return t.slice(0, i + 1); }
  return t;
}
// the discharge of a misfit row, as its first clause (up to the first semicolon)
export function dischargeOf(lesson) {
  const m = /DISCHARGE:\s*([^|]*)/.exec(lesson || "");
  return m ? plain(m[1]).split(";")[0].replace(/[.\s]+$/, "") : null;
}

export const GENERATED_RULE = "statements on record are taken as generated: request them, do not produce them again";

export function buildWhy({ S, G, v, t, m, exps, tree, config = {}, stages = null }) {
  const cfg = config.goals || {};
  const byId = new Map(v.all.map((x) => [x.id, x]));
  const me = byId.get(t);
  if (!me) return { task: t, missing: `${t} is not on the route to ${v.target}` };
  const lines = [];
  // 1, 2: Study's M-1 and mission
  if (S && S.meta) lines.push({ n: 1, text: `M-1: "${S.meta.says}"`, source: `Study ${S.files.studies} meta, ${S.meta.name}${S.meta.at ? `, ${S.meta.at}` : ""}` });
  else lines.push({ n: 1, text: "M-1: Study's harness/studies.json was not found", source: "none" });
  if (S && S.mission) lines.push({ n: 2, text: `Mission ${S.mission.name}: why, "${S.mission.why}"; how, "${S.mission.how}"`, source: `Study ${S.files.studies} missions.${S.mission.id}, from the README at ${String(S.mission.at || "?").slice(0, 8)}` });
  else lines.push({ n: 2, text: "Mission: not in Study", source: "none" });
  // 3: the Study study the task falls under
  const papersStudy = cfg.papers_study || null;
  const st = S && S.studies ? studyOfTask(m, t, exps || [], S, { papersStudy }) : null;
  const sd = st ? S.studies.find((x) => x.id === st.id) : null;
  lines.push(sd ? { n: 3, text: `Study ${sd.id}: "${sd.asks}" Study's answer so far: "${sd.answer}" (${sd.confWords})`, source: `Study ${S.files.studies}; under it by ${st.by}`, study: sd.id }
    : { n: 3, text: "Study: no Study study holds this task", source: "none", study: null });
  // 4: the publication milestone and the evidence it requires, in the plan's words
  const ms = G.milestones.find((x) => x.own.includes(t)) || G.milestones.find((x) => (x.laterParts || []).some((p) => p.startsWith(t + " ") || p.startsWith(t + "·")));
  const planFile = v.planFile || "GANTT.md";
  lines.push(ms ? { n: 4, text: `Milestone ${ms.id} · ${ms.title}, which it serves, requires: "${plain(ms.evidence)}"`, source: `${planFile}:${ms.line || "?"}`, milestone: ms.id }
    : { n: 4, text: "Milestone: none of the plan's milestones adds it", source: planFile });
  // 5: the task's own row, its first sentence
  lines.push({ n: 5, text: `Task ${t}: "${firstSentence(me.title)}"`, source: `${planFile}:${me.line || "?"}` });
  // 6: what its result lets the next ones do
  const succ = new Map(); for (const x of v.all) for (const r of x.requires) { if (!succ.has(r)) succ.set(r, []); succ.get(r).push(x.id); }
  const direct = (succ.get(t) || []).slice().sort();
  const behind = new Set(); { const s = [...direct]; while (s.length) { const x = s.pop(); if (behind.has(x)) continue; behind.add(x); s.push(...(succ.get(x) || [])); } }
  const name = (id) => { const x = byId.get(id); return x ? `${id} (${cutClause(firstSentence(x.title), 44)})` : id; };
  lines.push({ n: 6, text: direct.length ? `Its result lets ${direct.slice(0, 3).map(name).join(", ")}${direct.length > 3 ? ` and ${direct.length - 3} more` : ""} start; ${behind.size} task${behind.size === 1 ? "" : "s"} stand behind it in all` : "Nothing on the route waits on its result", source: `${planFile} Requires columns, by code`, direct, behind: behind.size });
  // 7: where this stands, the six stages computed from what is on record
  if (stages) lines.push({ n: 7, text: `WHERE THIS STANDS: ${marks(stages)}`, source: "stages.mjs, by code (--stage NAME for the rule and the evidence)", stages });
  // WHAT COUNTS
  const reg = misfitRegistry(tree, config.task || {});
  const dis = RELATIONAL_MISFITS.map((id) => { const r = reg && reg.rows.get(id); return { id, discharge: r ? dischargeOf(r.lesson) : null, line: r ? r.line : null }; });
  const counts = { text: `${dis.map((d) => `${d.id}: ${d.discharge ? cutClause(d.discharge, 100) : "no row in the registry"}`).join("; ")}; and ${GENERATED_RULE}.`,
    source: reg ? `${reg.file}:${uniq(dis.map((d) => d.line).filter(Boolean)).join(",")}; the generated rule is the research lead's` : "no misfit registry in the tree", misfits: dis };
  return { task: t, lines, counts, study: st, milestone: ms ? ms.id : null };
}

export function renderWhy(Y) {
  if (Y.missing) return [Y.missing];
  return ["WHY THIS WORK", ...Y.lines.map((l) => `  ${l.n}. ${l.text} [${l.source}]`), `WHAT COUNTS: ${Y.counts.text} [${Y.counts.source}]`];
}
