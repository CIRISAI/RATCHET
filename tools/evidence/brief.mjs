// One task's brief: what it stands on, the task and its legs, what waits on it, what is already on record that bears
// on it, what is against, the lessons registered, and the commands to pull each item in full. The same content feeds
// the picture (taskpic.mjs) and the text (--task ID --brief). Computed each time from the tree, the plan and the stores.
import { buildTask, lessonsOf, tiedStatements, taskIndex } from "./task.mjs";
import { renderWhy } from "./why.mjs";

const uniq = (a) => [...new Set(a)];

// a plain label: markdown and code marks dropped, the first n words, cut at a word, "…" when cut. Never empty: an
// empty text falls back to the next one given (never to a bare id unless nothing else is there).
export function cutWords(text, n = 8, ...fallbacks) {
  const clean = (s) => String(s ?? "").replace(/`([^`]*)`/g, "$1").replace(/\*\*?|__|#+\s/g, "").replace(/\[([^\]]*)\]\([^)]*\)/g, "$1").replace(/`/g, "").replace(/\s+/g, " ").trim().replace(/\s*[:;,]$/, "");
  let t = clean(text);
  for (const f of fallbacks) { if (t) break; t = clean(f); }
  const w = t.split(" ").filter(Boolean);
  if (w.length <= n) return w.join(" ");
  return w.slice(0, n).join(" ").replace(/[,;:.(\-–—]+$/, "") + "…";
}
// the same, also held under a number of characters (for a box of known width)
export function fitWords(text, n, maxChars) {
  const full = cutWords(text, 1e9).split(" ").filter(Boolean);
  let k = Math.min(n, full.length);
  const mk = (k) => full.slice(0, k).join(" ").replace(/[,;:.(\-–—]+$/, "") + (k < full.length ? "…" : "");
  while (k > 1 && mk(k).length > maxChars) k--;
  const s = mk(k);
  return s.length > maxChars ? s.slice(0, Math.max(1, maxChars - 1)) + "…" : s;
}

// cut at a clause boundary: the last ", ", "; ", " so ", " and " or " with " before max characters, else at a word
export function cutClause(text, max = 110) {
  const t = cutWords(text, 1e9);
  if (t.length <= max) return t;
  const head = t.slice(0, max);
  const marks = [/;\s(?=[^;]*$)/, /,\s(?=[^,]*$)/, /\s(so|and|with|where|which|but)\s(?=(?:(?!\s(so|and|with|where|which|but)\s).)*$)/];
  for (const re of marks) { const m = re.exec(head); if (m && m.index > max * 0.45) return head.slice(0, m.index).replace(/[,;:\s]+$/, "") + "…"; }
  return fitWords(t, 1e9, max);
}
// a theorem's label leads with what it concludes: lead-in clauses ("For …,", "Taking …,", "On …, for …,") are moved
// out when the sentence has a comma after them; the short name is always shown, since an agent requests by name
const LEADIN = /^(for|taking|on|given|if|when|with|at|let|under|in|over|across|from|assuming)\b/i;
export function conclusionLabel(says, name, max = 110) {
  let t = cutWords(says, 1e9), lead = "";
  // a record that says only how it is proved: show the name and that
  if (/^(all\s+)?by\b|^proof\b|^exact\b|^follows\b/i.test(t) && name) return `${String(name).split(".").slice(-2).join(".")}: its record says only "${cutClause(t, 40)}"`;
  // a closing "…, all by norm_num" or "by simp" says how, not what: dropped
  t = t.replace(/[,;]?\s*(among other windows,\s*)?(all\s+)?by\s+[\w_.]+\.?$/i, "").trim();
  // a lead-in followed by a colon: the conclusion is what follows the colon
  const colon = (() => { let d = 0; for (let i = 0; i < t.length - 1; i++) { const c = t[i]; if ("([{".includes(c)) d++; else if (")]}".includes(c)) d--; else if (c === ":" && t[i + 1] === " " && d === 0) return i; } return -1; })();
  if (LEADIN.test(t) && colon > 0 && colon < t.length - 8) { lead = t.slice(0, colon); t = t.slice(colon + 1).trim(); }
  else if (LEADIN.test(t)) {
    // the lead-in ends at the comma, outside brackets, after which the main clause opens with a determiner or a pronoun
    const commas = []; let d = 0;
    for (let i = 0; i < t.length; i++) { const c = t[i]; if ("([{".includes(c)) d++; else if (")]}".includes(c)) d--; else if (c === "," && d === 0) commas.push(i); }
    const main = commas.find((i) => /^\s*(the|a|an|it|its|each|every|this|these|that|there|no|all|any|one|both|light|[A-Z])\b/.test(t.slice(i + 1)) && i < t.length - 8);
    const cut = main != null ? main : commas[0];
    if (cut != null && cut < t.length - 8) { lead = t.slice(0, cut); t = t.slice(cut + 1).trim(); }
    // the part after the lead-in only says how it is proved: the statement is the lead-in itself
    if (/^(all\s+)?by\b|^proof\b|^exact\b/i.test(t)) { t = lead; lead = ""; }
  }
  const short = name ? String(name).split(".").slice(-2).join(".") : null;
  const tail = short ? ` [${short}]` : "";
  const budget = max - tail.length;
  t = t.charAt(0).toUpperCase() + t.slice(1);
  // a long conclusion keeps its frame: bracketed detail folds to "(…)" before any cut
  if (t.length > budget) t = t.replace(/\(([^()]{12,})\)/g, "(…)");
  if (lead) { const withLead = `${t.replace(/\.$/, "")} (${lead.charAt(0).toLowerCase() + lead.slice(1)})`; t = withLead.length <= budget ? withLead : t; }
  return cutClause(t, budget) + tail;
}

export const RELATIONAL = ["M-LONE-READ-FOR-A-JOINT", "M-READER-LEFT-OUT", "M-JOINT-NOT-MEASURED"];

export function buildBrief({ m, v, W, t, tree, config }) {
  const byTask = new Map(v.all.map((x) => [x.id, x]));
  const me = byTask.get(t);
  if (!me) return { task: t, missing: `${t} is not on the route to ${v.target}` };
  const succ = new Map(); for (const x of v.all) for (const r of x.requires) { if (!succ.has(r)) succ.set(r, []); succ.get(r).push(x.id); }
  const box = (id) => { const x = byTask.get(id); return x ? { id, title: cutWords(x.title, 6, id), standing: x.standing.words, critical: v.critical.some((c) => c.id === id), layer: x.layer } : { id, title: "not on the route", standing: "" }; };
  const direct = me.requires.slice();
  const further = uniq(direct.flatMap((r) => (byTask.get(r) ? byTask.get(r).requires : []))).filter((x) => !direct.includes(x));
  const dependents = (succ.get(t) || []).slice();
  const behind = new Set(); { const st = [...dependents]; while (st.length) { const x = st.pop(); if (behind.has(x)) continue; behind.add(x); st.push(...(succ.get(x) || [])); } }
  const rag = (c) => (/green/.test(c) ? "G" : c === "replayed" ? "P" : /amber/.test(c) ? "A" : c === "red" ? "R" : "grey");
  const legs = (W ? W.legs.filter((l) => l.tasks.includes(t)) : []).map((l) => ({
    claim: l.claim, label: cutClause(l.says || l.claim, 110), colour: l.colour, rag: rag(l.colour), identified: !!l.identified,
    grey: l.colour === "grey", carrier: (l.theorems && l.theorems[0]) || (l.tied && l.tied[0] && l.tied[0].id) || null, why: l.why, against: l.against || [],
    test: l.identification ? l.identification.test : null, owner: l.identification ? l.identification.owner : null,
  })).sort((a, b) => ["G", "P", "A", "R", "grey"].indexOf(a.rag) - ["G", "P", "A", "R", "grey"].indexOf(b.rag) || (b.identified - a.identified));
  // on record: the task's statements by level, strongest first
  const q = buildTask({ m, t, tree, config, legs: W });
  const rec = [];
  for (const x of q.level.proof) for (const th of x.theorems.length ? x.theorems : [{ theorem: null, at: null }]) rec.push({ rank: th.at ? 0 : 3, label: conclusionLabel(x.says || th.theorem || x.id, th.theorem), kind: "theorem", group: th.at ? th.at.split(":")[0] : x.id, where: th.at || x.id, checked: !!th.at, id: x.id, theorem: th.theorem });
  for (const x of q.level.evidence) {
    const metBefore = x.comparisons.some((c) => c.sealed === "before" && c.match === "met");
    const missed = x.comparisons.some((c) => c.match === "missed");
    rec.push({ rank: metBefore && !missed ? 1 : 2, label: cutClause(x.says || x.id, 110), kind: "read", group: x.id.replace(/\.[^.]+$/, ""), where: x.id, id: x.id, rules: x.comparisons.length ? `${x.comparisons.filter((c) => c.match === "met").length} met at most, ${x.comparisons.filter((c) => c.match === "missed").length} missed` : "no rule" });
  }
  for (const x of [...q.level.claim, ...q.level.other]) {
    if (x.id.startsWith((config.clusters || {}).claim_prefix || "\u0000")) continue;
    const kind = /ruled|ruling/i.test(`${x.kind} ${x.says}`) ? "ruling" : x.kind === "definition" ? "identification" : "derivation";
    rec.push({ rank: 4, label: cutClause(x.says || x.id, 110), kind, group: x.id.replace(/\.[^.]+$/, ""), where: x.id, id: x.id });
  }
  rec.sort((a, b) => a.rank - b.rank || a.where.localeCompare(b.where));
  const onRecordAll = uniq(rec.map((r) => r.id)).map((id) => rec.find((r) => r.id === id));
  // the spread of what exists: at most two rows per Lean file or experiment, the second saying how many more it holds
  const perGroup = new Map(); for (const r of onRecordAll) perGroup.set(r.group, (perGroup.get(r.group) || 0) + 1);
  const taken = new Map(), onRecord = [];
  for (const r of onRecordAll) { const n = taken.get(r.group) || 0; if (n >= 2) continue; taken.set(r.group, n + 1); onRecord.push(n === 1 && perGroup.get(r.group) > 2 ? { ...r, more: `+${perGroup.get(r.group) - 2} more in ${r.group.split("/").pop()}` } : r); }
  // against
  // against, each in full: the claim short, then what qualifies it and why, from the link record's own because
  const linkOf = (from, rel, to) => [...m._g.rec.values()].find((r) => r.type === "link" && r.relation === rel && r.from && r.from.record === from && r.to && r.to.record === to);
  const say = (id) => { const r = m._g.rec.get(id); return r && r.says ? cutClause(r.says, 50) : id; };
  const againstOne = (subject, a) => {
    const k = /^(\S+) (qualifies|contradicts|corrects) (\S+)$/.exec(a);
    if (k) { const l = linkOf(k[1], k[2], k[3]); return `${cutClause(subject, 40)}: ${say(k[1])} ${k[2]} it${l && l.because ? `, because ${(() => { const b = cutClause(l.because, 60); return b.charAt(0).toLowerCase() + b.slice(1); })()}` : ""}`; }
    const mm = /^(\S+): missed "(.*)"$/.exec(a);
    if (mm) return `${cutClause(subject, 40)}: the rule "${cutClause(mm[2], 50)}" was missed (${mm[1]})`;
    return `${cutClause(subject, 40)}: ${cutClause(a, 70)}`;
  };
  const against = uniq([
    ...legs.flatMap((l) => l.against.map((a) => againstOne(l.label, a.replace(/^[^:]+: (?=\S+ (qualifies|contradicts|corrects) )/, "")))),
    ...q.level.evidence.filter((x) => x.comparisons.some((c) => c.match === "missed")).map((x) => `${cutClause(x.says || x.id, 50)}: a rule missed (${x.id})`),
    ...q.links.filter((l) => /\b(qualifies|contradicts|corrects)\b/.test(l)).map((l) => { const k = /^(\S+) (\S+) (\S+)$/.exec(l); return k ? againstOne(say(k[3]), l) : l; }),
  ]);
  // lessons: the task's stakes and its neighbours', and the three relational ones always
  const TI = taskIndex(m);
  const lessonsFrom = new Map();
  const addL = (id, src) => { if (!lessonsFrom.has(id)) lessonsFrom.set(id, new Set()); lessonsFrom.get(id).add(src); };
  for (const e of q.experiments) for (const id of e.lessons.ids || []) addL(id, t);
  for (const n of [...direct, ...dependents]) if (tiedStatements(m, n, TI).experiments.length) for (const x of buildTask({ m, t: n, tree, config }).experiments) for (const id of x.lessons.ids || []) addL(id, n);
  for (const id of RELATIONAL) addL(id, "always");
  const lessons = [...lessonsFrom].map(([id, s]) => ({ id, from: [...s] })).sort((a, b) => (RELATIONAL.includes(b.id) - RELATIONAL.includes(a.id)) || a.id.localeCompare(b.id));
  // to request
  const req = [];
  for (const l of legs) req.push(`node tools/evidence/graph.mjs --claim ${l.claim} --down`);
  for (const r of onRecord.slice(0, 12)) req.push(r.kind === "theorem" && r.checked ? `${r.where.split(":")[0]}  (theorem ${r.theorem}, line ${r.where.split(":")[1]})` : `node tools/evidence/graph.mjs --record ${r.id}`);
  req.push(`node tools/evidence/graph.mjs --task ${t}`);
  return {
    task: t, target: v.target, title: cutWords(me.title, 10, t), standing: me.standing.words, critical: v.critical.some((c) => c.id === t), layer: me.layer,
    standsOn: { direct: direct.map(box), further: further.map(box) }, dependents: dependents.map(box), behind: behind.size,
    legs, onRecord, against, lessons, request: uniq(req),
    drawnFrom: { plan: `${v.planFile} at ${v.commit ? v.commit.slice(0, 8) : "?"}${v.branch ? ` (${v.branch})` : ""} in ${v.tree}`, lean: v.leanTree || v.tree, store: m.forward ? m.forward.dir || null : null },
    counts: { statements: q.statements, legs: legs.length },
  };
}

export function renderBrief(B, { forward = null, date = new Date().toISOString().slice(0, 10) } = {}) {
  if (B.missing) return [B.missing];
  const L = [];
  if (B.why) L.push(...renderWhy(B.why), "");
  if (B.where) L.push(B.where);
  const st = (b) => `${b.id} ${b.title} [${b.standing || "?"}]${b.critical ? " (critical chain)" : ""}`;
  L.push(`BRIEF FOR ${B.task}: ${B.title}${B.title.endsWith("…") ? "" : "."} Standing: ${B.standing}.${B.critical ? " On the critical chain." : ""} Layer ${B.layer} of the route to ${B.target}.`);
  L.push(`Drawn from ${B.drawnFrom.plan}; Lean files from ${B.drawnFrom.lean}${forward ? `; forward store ${forward}` : ""}; ${date}. A tie is where to read, not a finding; met is at most.`);
  L.push("", "STANDS ON", ...B.standsOn.direct.map((b) => `  ${st(b)}`), ...(B.standsOn.further.length ? ["  one step further back:", ...B.standsOn.further.map((b) => `    ${st(b)}`)] : []));
  if (!B.standsOn.direct.length) L.push(/^(proved|run)\b/.test(B.standing || "") ? "  nothing: it needed nothing first, and it is run" : "  nothing: it can start now");
  L.push("", `LEGS (claims tied to ${B.task}; G proved, A thin, amended or with something against, R owed or nothing on record, grey an identification or ruling with nothing proved)`);
  if (!B.legs.length) L.push("  no steelman claim is tied to this task");
  for (const l of B.legs) L.push(`  ${l.rag}${l.identified ? " id" : ""}  ${l.label} | ${l.carrier || "nothing carries it"} | ${l.claim}${l.test ? ` | test: ${l.test}; owner: ${l.owner}` : ""}`);
  L.push("", `WAITS ON IT: ${B.dependents.map((b) => b.id + " " + b.title).join("; ") || "nothing"}; ${B.behind} tasks behind it in all`);
  L.push("", `ALREADY ON RECORD THAT BEARS ON THIS TASK (strongest first; ${B.onRecord.length} in all)`);
  if (!B.onRecord.length) L.push("  nothing tied yet");
  for (const r of B.onRecord.slice(0, 12)) L.push(`  ${r.label} | ${r.kind}${r.kind === "theorem" ? (r.checked ? ", checked" : ", the tree lacks it") : r.rules ? `, ${r.rules}` : ""} | ${r.where}${r.more ? ` | ${r.more}` : ""}`);
  if (B.onRecord.length > 12) L.push(`  (+${B.onRecord.length - 12} more: --task ${B.task})`);
  L.push("", "AGAINST", ...(B.against.length ? B.against.slice(0, 10).map((a) => `  ${a}`) : ["  nothing on record"]));
  L.push("", "LESSONS (misfit ids; the three relational ones always)", `  ${B.lessons.map((l) => `${l.id}${l.from.includes("always") ? "" : ` (${l.from.join(", ")})`}`).join("; ")}`);
  L.push("", "TO REQUEST (run from the repository root)", ...B.request.map((r) => `  ${r}`));
  return L;
}
