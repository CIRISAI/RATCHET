// Legs: each claim on the route to a milestone (a claim record tied to a task the milestone needs), weighed by what is
// consolidated under it. The weight is computed by fixed rules from the graph and the tree given; the tool judges
// nothing. What would help a weak leg is a reader's proposal, read from weak_links.json if it is there.
//
// The rules, in order (the first that applies):
//   grey, dotted     the claim's class is an identification or a ruling (config legs.grey_classes): it is the claim;
//   red, dashed      the class is owed, or nothing is on record under it (no theorem, no record it rests on);
//   thick green      a theorem found in the tree's Lean files states it, the class is derived and checked, and the
//                    theorem takes no measured, ruled or owed input and the claim rests on no record;
//   medium green     derived and checked GIVEN inputs: each record it rests on has evidence from two or more different
//                    experiments under rules sealed before and met at most, none missed, nothing against, and no
//                    measured Lean input lacks a record; ruled inputs are allowed and counted;
//   amber            anything else on record: one experiment, a rule sealed after, a derivation no machine checked, a
//                    near duplicate that disagrees, a measured input with no record, or something waits for a person.
// Width within a colour: the number of different experiments under the leg, capped.
import fs from "node:fs";
import path from "node:path";
import { drill, leanIndex, binders, leanTreesOf } from "./clusters.mjs";
import { theoremOf } from "./graph.mjs";
import { loadPage2, identificationOf } from "./chain2.mjs";

const uniq = (a) => [...new Set(a)];
export const ORDER = ["red", "amber, against", "amber", "grey", "replayed", "medium green", "thick green"];
export const LEG_RULES = [
  ["thick green", "a checked theorem in the tree states it, with no measured, ruled or owed input; restatements folded in"],
  ["medium green", "derived and checked given inputs, each input evidenced by 2+ experiments under rules sealed before, met at most, nothing against"],
  ["replayed", "would be amber, nothing against: run grounds marked replay: one file in the tree that shows the outputs equal (byte-equal, byte for byte, bit for bit, byte-identical, REPRODUCED, or one sha-256 digest twice), or two files equal byte for byte with the scheduler's lines removed; a computation run once stays amber"],
  ["amber", "one experiment, a rule sealed after, an unchecked derivation, a disagreeing near duplicate, or a wait for a person"],
  ["red", "owed (its class, or a debt: its id's slug carries the token owed, with no proof or run of its own; never a credit to prior art), whatever it rests on, or nothing on record under it (no theorem named, no record, no derivation document)"],
  ["grey", "an identification or a ruling with nothing proved under it: it is the claim, neither weak nor strong"],
  ["proved and identified", "the proved half carries the weight (drawn thick green, tagged id); the reading is named and owned by a task"],
  ["against", "corrects and contradicts count against; qualifies from a record grounding on a Lean proof or a run is support with scope; a link from a record of a superseded draft (its plan stake not frozen, and a frozen stake's head says it replaces or supersedes it) or from a choice with no proof or run behind it weighs nothing"],
];

// superseded drafts (see the against rule): records -> the experiments whose plan stake a frozen stake replaces
export function supersession(records, tree) {
  const stakeOfExp = new Map();
  { const votes = new Map(), plans = new Map();
    for (const r of records) { if (!r._experiment || !["choice", "question", "definition"].includes(r.kind)) continue; plans.set(r._experiment, (plans.get(r._experiment) || 0) + 1);
      const ps = new Set((r.grounds || []).filter((g) => g.role === "source").map((g) => g.ref && g.ref.place && g.ref.place.path).filter((p) => p && /STAKE[\w.-]*\.md$/.test(p)));
      for (const p of ps) { const k = r._experiment; if (!votes.has(k)) votes.set(k, new Map()); votes.get(k).set(p, (votes.get(k).get(p) || 0) + 1); } }
    for (const [e, vm] of votes) { const [p, n] = [...vm].sort((a, b) => b[1] - a[1])[0]; if (n * 2 >= plans.get(e)) stakeOfExp.set(e, p); } }
  // a stake's heads in every tree given (a branch can hold a later, frozen copy)
  const headsOf = (p) => leanTreesOf(tree).map((t) => path.join(t, p)).filter((f) => fs.existsSync(f)).map((f) => fs.readFileSync(f, "utf8").split("\n").slice(0, 20).join("\n"));
  const isFrozen = (h) => { const t = h.split("\n").slice(0, 15).join("\n"); return /\bFROZEN\b/.test(t) || /(^|\.\s+|\n)Frozen\b/.test(t) || /^status:\s*Frozen\b/m.test(t); };
  const frozenStakes = [...new Set(stakeOfExp.values())].filter((p) => headsOf(p).some(isFrozen));
  const replaces = (q, p) => { const b = path.basename(p); return headsOf(q).filter(isFrozen).some((h) => h.replace(/\s+/g, " ").split(/(?<=\.)\s+(?=[A-Z])/).some((sent) => sent.includes(b) && /\breplaces?\b|\bsupersede/i.test(sent))); };
  const supersededStake = (p) => { const hs = headsOf(p); if (!hs.length || hs.some(isFrozen)) return false; return frozenStakes.some((q) => q !== p && replaces(q, p)); };
  const supersededExp = new Set([...stakeOfExp].filter(([, p]) => supersededStake(p)).map(([e]) => e));
  return { supersededExp, stakeOfExp };
}

// replayed: run grounds whose "how" starts with "replay", on files in the tree. One such file (its lines, when its
// place's "at" says "line N" or "lines N-M") shows the outputs equal: words of equality, or one sha-256 digest twice;
// or two such files are equal, byte for byte, once lines matching config legs.replay_ignore (a scheduler's own lines,
// which carry job ids and times) are removed
const EQUAL_WORDS = /byte-equal|byte for byte|bit for bit|bit-for-bit|byte-identical|bit-equal|\bREPRODUCED\b/;
export function replayOf(s, tree, cfg = {}) {
  const out = [], files = [];
  const ignore = new RegExp(cfg.replay_ignore || "^grace-sched:");
  for (const g of (s && s.grounds) || []) {
    const pl = g.ref && g.ref.place;
    if (g.role !== "run" || !pl || !/^replay\b/i.test(g.how || "")) continue;
    const f = path.join(tree, pl.path || "");
    if (!pl.path || !fs.existsSync(f) || !fs.statSync(f).isFile()) continue;
    const text = fs.readFileSync(f, "utf8");
    let lines = text.split("\n");
    const m = /\blines?\s+(\d+)(?:\s*[-–]\s*(\d+))?/.exec(String(pl.at || ""));
    if (m) lines = lines.slice(Number(m[1]) - 1, Number(m[2] || m[1]));
    const words = lines.find((l) => EQUAL_WORDS.test(l) && !/\bNOT REPRODUCED\b/.test(l) && !/\bnot (?:byte-equal|reproduced)\b/i.test(l));
    const digs = lines.flatMap((l) => l.match(/\b[0-9a-f]{64}\b/g) || []);
    const twice = digs.find((d, i) => digs.indexOf(d) !== i);
    if (words || twice) out.push({ file: pl.path, at: pl.at || null, shows: words ? words.trim().slice(0, 100) : `sha-256 ${twice.slice(0, 12)} twice` });
    files.push({ file: pl.path, body: text.split("\n").filter((l) => !ignore.test(l)).join("\n") });
  }
  for (let i = 0; i < files.length; i++) for (let j = i + 1; j < files.length; j++) if (files[i].body.length && files[i].body === files[j].body) out.push({ file: `${files[i].file} = ${files[j].file}`, at: null, shows: `equal byte for byte, lines matching ${ignore.source} removed` });
  return out;
}

// D: the claim drilled (its own grounds) plus D.ties, what is tied to it (tiesOf below)
export function weighLeg(D, opts = {}) {
  const cfg = opts.cfg || {};
  const greyRe = new RegExp(cfg.grey_classes || "theory|definition|ruled|ruling|identification", "i");
  const cls = D.claim.class || "";
  const T = D.ties || { theorems: [], records: [], derivations: [], against: [], other: 0, background: 0 };
  const ownThm = D.proof.theorems, tieThm = T.theorems;
  // one theorem counted once, whether the claim names it or a tied record does
  const thms = [...ownThm, ...tieThm].filter((t) => t.at).filter((t, i, a) => a.findIndex((x) => x.theorem === t.theorem) === i);
  const named = ownThm.length + tieThm.length;
  const unchecked = [...ownThm, ...tieThm].filter((t) => !t.at).length + (/unchecked/.test(cls) && !thms.length ? 1 : 0);
  const leanIn = thms.flatMap((t) => (t.inputs || []).filter((b) => !["hypothesis", "structure"].includes(b.kind)));
  const inputs = D.evidence.filter((e) => !e.lean);
  const support = T.records;
  const recs = [...inputs, ...support];
  const exps = uniq(recs.flatMap((e) => (e.near ? e.near.experiments : e.exact ? e.exact.experiments : e.experiment ? [e.experiment] : [])));
  const cmp = recs.flatMap((e) => e.comparisons || []);
  const before = cmp.filter((c) => c.sealed === "before"), after = cmp.filter((c) => c.sealed === "after");
  const derivs = (D.derivations || 0) + T.derivations.length;
  const count = (xs) => ({ theorems: xs.th.filter((t) => t.at).length, unchecked: xs.th.filter((t) => !t.at).length, records: xs.rec.length, experiments: uniq(xs.rec.flatMap((e) => (e.near ? e.near.experiments : e.experiment ? [e.experiment] : []))).length, derivations: xs.der });
  const has = {
    theorems: { checked: thms.length, unchecked, folded: thms.reduce((a, t) => a + (t.corollaries || []).length, 0) },
    derivations: derivs,
    experiments: { count: exps.length, before: before.length, after: after.length, met: cmp.filter((c) => c.match === "met").length, missed: cmp.filter((c) => c.match === "missed").length },
    observations: D.observations || 0,
    rulings: leanIn.filter((b) => b.kind === "ruled").length + D.proof.ruled.length,
    identifications: greyRe.test(cls) ? 1 : 0,
    measuredLeanInputs: leanIn.filter((b) => b.kind === "measured").length,
    waits: D.waits || 0,
    own: count({ th: ownThm, rec: inputs, der: D.derivations || 0 }),
    ties: { ...count({ th: tieThm, rec: support, der: T.derivations.length }), against: T.against.length, other: T.other, background: T.background },
  };
  const against0 = [...D.claim.against.filter((a) => !/^disagree:/.test(a)), ...T.against, ...support.flatMap((e) => (e.against || []).map((a) => `${e.record}: ${a}`))];
  // "corrects" and "contradicts" count against; a "qualifies" link from a proved or run result (its record grounds on a
  // Lean proof or a run) narrows scope without contradicting: support with scope, its scope printed (ruled 2026-12-19).
  // A link from a record of a superseded draft, or from a choice with no proof or run behind it, weighs nothing.
  const isScope = (a) => { const m = /(?:^|: )(\S+) qualifies /.exec(a); return !!(opts.qualifiesSupport && m && opts.isResult && opts.isResult(m[1])); };
  const fromOf = (a) => { const m = /(?:^|: )(\S+) (?:qualifies|corrects|contradicts) /.exec(a); return m ? m[1] : null; };
  const aside = uniq(against0.filter((a) => opts.setAside && fromOf(a) && opts.setAside(fromOf(a))));
  const scoped = uniq(against0.filter((a) => !aside.includes(a) && isScope(a)));
  const against = against0.filter((a) => !aside.includes(a) && !isScope(a));
  const disagree = [...D.claim.against.filter((a) => /^disagree:/.test(a)), ...support.flatMap((e) => (e.near && e.near.disagree || []).map((d) => `disagree: ${d}`))];
  let colour, why, by = null;
  const nothing = !named && !recs.length && !leanIn.length && !derivs;
  const evidenced = (e) => e.near && e.near.experiments.length >= 2 && (e.comparisons || []).some((c) => c.sealed === "before" && c.match === "met") && !(e.comparisons || []).some((c) => c.match === "missed" || c.sealed === "after") && !(e.against || []).length;
  const isId = greyRe.test(cls) && !/derived|measured/.test(cls);
  const cleanThm = thms.length && !leanIn.some((b) => ["measured", "ruled", "owed"].includes(b.kind));
  let identified = false;
  // the lead's ruling, 2026-12-18: "proven and identified is still strong". An identification resting on a checked
  // theorem with no measured, ruled or owed input is drawn by the theorem rule, marked as identified.
  // a DEBT: the id's slug (its last part) carries the token "owed", which the author chose, and no Lean proof or run is
  // among its own grounds; a credit to prior art never is. A debt is red whatever it rests on (its rests_on shows what
  // the debt is tied to). The claim's words are not matched: a result that names a remaining debt keeps its colour,
  // and the owed clause of its sentence prints beside it as scope. "Open" alone is no debt.
  const slug = String(D.claim.id || "").split(".").slice(-1)[0];
  const debtWords = /(^|_)owed(_|$)/.test(slug) ? `its id ${slug} names it owed` : null;
  const owedClause = (/[^.;]*\bowed\b[^.;]*/i.exec(String(D.claim.says || "")) || [])[0];
  const credit = /credit|prior[ _]art/i.test(`${D.claim.id || ""} ${D.claim.label || ""}`);
  const debt = !!debtWords && !credit && !D.claim.ownProofOrRun;
  if (debt) { colour = "red"; why = `a debt: ${debtWords} (what it rests on shows what the debt is tied to)`; }
  else if (isId && cleanThm && !inputs.length && !against.length && !disagree.length && !has.waits) {
    colour = "thick green"; identified = true; by = thms.map((t) => `${t.theorem}${t.by ? ` (tied by ${t.by})` : ""}`); why = `proved and identified: ${by.join(", ")}; the reading is the claim's (class ${cls})`;
  }
  else if (isId) { colour = "grey"; why = `class ${cls}${thms.length ? "; its theorem takes a measured, ruled or owed input, or something is against it" : "; nothing proved under it"}`; }
  else if (/owed/.test(cls) || nothing) { colour = "red"; why = /owed/.test(cls) ? "class owed" : "nothing on record under it or tied to it"; }
  else if (thms.length && !leanIn.some((b) => ["measured", "ruled", "owed"].includes(b.kind)) && !inputs.length && !against.length && !disagree.length && !has.waits) {
    colour = "thick green"; by = thms.map((t) => `${t.theorem}${t.by ? ` (tied by ${t.by})` : ""}`); why = `${by.join(", ")}, no input`;
  }
  else {
    const ok = thms.length > 0 && inputs.every(evidenced) && !leanIn.some((b) => b.kind === "measured" || b.kind === "owed") && !disagree.length && !has.waits && !against.length;
    if (ok) { colour = "medium green"; by = thms.map((t) => `${t.theorem}${t.by ? ` (tied by ${t.by})` : ""}`); why = `${by.join(", ")} given ${inputs.length} evidenced input${inputs.length === 1 ? "" : "s"}${has.rulings ? ` and ${has.rulings} ruling${has.rulings === 1 ? "" : "s"}` : ""}`; }
    else {
      colour = against.length ? "amber, against" : "amber";
      const r = [];
      if (exps.length === 1) r.push("one experiment");
      if (recs.length && !exps.length) r.push("records with no experiment");
      if (after.length) r.push(`${after.length} rule${after.length === 1 ? "" : "s"} sealed after`);
      if (inputs.some((e) => !evidenced(e))) r.push("an input not evidenced by two experiments under rules sealed before");
      if (unchecked) r.push([...ownThm, ...tieThm].some((t) => !t.at) ? "a theorem named that the tree's Lean files lack" : "a derivation no machine checked");
      if (derivs && !thms.length) r.push(`${derivs} derivation document${derivs === 1 ? "" : "s"}, no checked theorem`);
      if (disagree.length) r.push("a near duplicate that disagrees");
      if (has.measuredLeanInputs) r.push(`${has.measuredLeanInputs} measured Lean input${has.measuredLeanInputs === 1 ? "" : "s"} with no record`);
      if (leanIn.some((b) => b.kind === "ruled") && !/derived/.test(cls)) r.push("a ruled Lean input");
      if (has.waits) r.push("waits for a person");
      if (!thms.length && /measured/.test(cls)) r.push(`class ${cls}`);
      if (against.length) r.push(`${against.length} against`);
      why = r.join("; ") || `class ${cls}`;
    }
  }
  // replayed: what would be plain amber, with a replay on record showing the outputs equal
  if (colour === "amber" && (D.replayed || []).length) { colour = "replayed"; why = `replayed, outputs equal: ${D.replayed.map((r) => `${r.file}${r.at ? ` (${r.at})` : ""}`).join(", ")}; otherwise amber: ${why}`; }
  if (!debt && owedClause) why = `${why}; owed, as its sentence says (scope): "${owedClause.trim().slice(0, 120)}"`;
  if (scoped.length) why = `${why}; ${scoped.length} qualif${scoped.length === 1 ? "ies" : "y"} from a proved or run result: support with scope`;
  return { colour, why, by, identified, theorems: thms.map((t) => t.theorem), against: against.slice(0, 12), scoped, setAside: aside, qualifiesAgainst: uniq(against0.filter((a) => / qualifies /.test(a))), untiedTheorems: [...ownThm, ...tieThm].filter((t) => !t.at).map((t) => t.theorem), has, width: Math.min(opts.cap || 6, Math.max(1, exps.length)), experiments: exps.length, replayed: D.replayed || [], statementNotCompared: /green/.test(colour) };
}

// what is tied to a claim beyond its own grounds: link records of a supporting relation either way, links that count
// against, and statements a use ties to one of the claim's tasks when weak_links.json or a re-tie names them for it
// towardOnly: a supporting link counts only when it points at the claim (its "to"); off for legs, on for --paper PAPER.md
export function tiesOf({ claim, tasks, C, m, tree, cfg, help, reties, towardOnly = false, notTie = null }) {
  const { byId, linkBy, cmpBy, exactOf, nearOf, expOf } = C._c;
  const FOR = new Set(cfg.tie_relations || ["supports", "tests", "repeats", "same_evidence", "case_of"]);
  const AGAINST = new Set(cfg.against_relations || ["qualifies", "corrects", "contradicts"]);
  const out = { theorems: [], records: [], derivations: [], against: [], other: 0, background: 0, statements: [] };
  const seen = new Set([claim]);
  const tied = [];
  for (const l of linkBy.get(claim) || []) {
    const other = l.from.record === claim ? l.to && l.to.record : l.from.record;
    if (!other || !byId.has(other) || (notTie && notTie(other))) continue;
    // a link counts against its target only; for its source it is the source's own content
    if (AGAINST.has(l.relation)) { if (l.to && l.to.record === claim) out.against.push(`${other} ${l.relation} ${claim}`); continue; }
    if (FOR.has(l.relation) && !seen.has(other) && (!towardOnly || (l.to && l.to.record === claim))) { seen.add(other); tied.push({ id: other, by: `${l.relation} link ${l.id}` }); }
  }
  const named = new Set(); const entry = help ? JSON.stringify(help) : "";
  const fromRetie = (reties && reties.get(claim)) || [];
  for (const u of fromRetie) {
    const sid = u.statement && u.statement.record;
    if (!sid || !byId.has(sid)) continue;
    const task = String(u.task).replace(/^.*GANTT\.md\s+/, "").split(":")[0];
    if (!tasks.includes(task)) continue;
    if (u.role === "background" || /\bbackground\b/i.test(u.why || "")) { if (!seen.has(sid)) { seen.add(sid); out.background++; } continue; }
    if (!seen.has(sid)) { seen.add(sid); tied.push({ id: sid, by: `use ${u.id} (${u.role})` }); }
    named.add(sid);
  }
  void entry;
  const lx = leanIndex(tree, cfg);
  for (const t of tied) {
    const s = byId.get(t.id);
    out.statements.push({ id: t.id, by: t.by, strength: s.strength || null });
    let counted = false;
    for (const g of s.grounds || []) {
      const pl = g.ref && g.ref.place;
      if (g.role === "proof" && pl && /\.lean$/.test(pl.path || "")) {
        const nm = theoremOf(pl); const key = nm ? nm.replace(/^theorem:/, "") : null;
        const at = key && lx.where.has(key) ? lx.where.get(key) : null;
        const inputs = at ? binders(tree, at).map((b) => { const k = (cfg.lean_inputs || {})[b.type.split(".").pop()]; return k ? { ...b, kind: k } : null; }).filter(Boolean) : [];
        if (key && !out.theorems.some((x) => x.theorem === key)) out.theorems.push({ theorem: key, at, inputs, corollaries: [], by: t.id });
        counted = true;
      }
    }
    if ((s.grounds || []).some((g) => g.role === "run")) {
      const x = exactOf.get(t.id), n = nearOf.get(t.id);
      out.records.push({ record: t.id, by: t.by, exact: x ? { id: x.id, members: x.members, experiments: x.experiments, evidence: x.evidence.length } : null, near: n ? { id: n.id, experiments: n.experiments, disagree: n.disagree, how: n.how, conditions: n.conditions } : { experiments: [expOf(s)].filter(Boolean), disagree: [] }, experiment: expOf(s), comparisons: (cmpBy.get(t.id) || []).map((c) => ({ sealed: c.sealed, match: c.match || c.state, clause: c.clause })), against: (n ? n.against : []) });
      counted = true;
    }
    if (!counted) {
      const src = (s.grounds || []).find((g) => g.ref && g.ref.place && /\.md$/.test(g.ref.place.path || ""));
      if (src) { if (!out.derivations.includes(src.ref.place.path)) out.derivations.push(src.ref.place.path); }
      else out.other++;
    }
  }
  return out;
}

export function hasLine(h) {
  const p = [];
  if (h.own && h.ties) p.unshift(`from its own grounds: ${h.own.theorems} theorems checked, ${h.own.records} records (${h.own.experiments} experiments), ${h.own.derivations} derivations / from ties: ${h.ties.theorems} theorems checked${h.ties.unchecked ? ` (${h.ties.unchecked} the tree lacks)` : ""}, ${h.ties.records} records (${h.ties.experiments} experiments), ${h.ties.derivations} derivations, ${h.ties.against} against${h.ties.background ? `, ${h.ties.background} background (adds nothing)` : ""}${h.ties.other ? `, ${h.ties.other} other` : ""} ||`);
  p.push(`theorems ${h.theorems.checked} checked, ${h.theorems.unchecked} unchecked${h.theorems.folded ? ` (+${h.theorems.folded} folded)` : ""}`);
  p.push(`derivations ${h.derivations}`);
  p.push(`experiments ${h.experiments.count} (rules ${h.experiments.before} before, ${h.experiments.after} after; ${h.experiments.met} met at most, ${h.experiments.missed} missed)`);
  p.push(`observations ${h.observations}`, `rulings ${h.rulings}`, `identifications ${h.identifications}`);
  if (h.waits) p.push(`${h.waits} wait${h.waits === 1 ? "s" : ""} for a person`);
  return p.join("; ");
}

// the legs on the route to the path's target: claims tied to a task it needs
// what weighing one claim needs, built once: the config, the disputed rows, the help file, re-ties, results and drafts
export function legContext({ C, m, tree, forward, config }) {
  const cfg = { ...(config.clusters || {}), ...(config.picture || {}), ...(config.legs || {}) };
  const disputed = m._g.disputed || { byStatement: new Map() };
  const obsRe = cfg.observation_what ? new Set(cfg.observation_what) : new Set(["value"]);
  const rd = (f) => { const p = path.resolve(forward || ".", f || ""); return f && fs.existsSync(p) ? JSON.parse(fs.readFileSync(p, "utf8")) : null; };
  const help = rd(cfg.weak_links || "weak_links.json");
  const helpOf = (id, line) => { if (!help) return null; const xs = Array.isArray(help) ? help : help.legs || []; return xs.find((x) => x.claim === id || (line && x.line === line)) || null; };
  // re-tie use records, by the leg their re-tie names: a link of the same re-tie says "for the leg <claim>"
  const reties = new Map(), legOfRetie = new Map();
  const rx = new RegExp(cfg.retie_native || "re-tie (\\d+) of [^,]*, for the leg (\\S+)");
  const pfx = cfg.retie_prefix || "weak.reties.";
  for (const r of m._g.rec.values()) if (r.type === "link" && r.native) { const k = rx.exec(r.native); if (k) { if (!legOfRetie.has(k[1])) legOfRetie.set(k[1], new Set()); legOfRetie.get(k[1]).add(k[2].replace(/[.,;]$/, "")); } }
  for (const r of m._g.rec.values()) if (r.type === "use" && r.id.startsWith(pfx)) { const k = new RegExp(`^${pfx.replace(/\./g, "\\.")}r(\\d+)\\.`).exec(r.id); if (!k) continue; for (const leg of legOfRetie.get(k[1]) || []) { if (!reties.has(leg)) reties.set(leg, []); reties.get(leg).push(r); } }
  // a record is a proved or run result when it grounds on a Lean proof or a run
  // (a proof ground names its Lean file by a place, or by a file digest whose "at" names the .lean file)
  const isResult = (rid) => { const r = m._g.rec.get(rid); return !!(r && (r.grounds || []).some((g) => g.role === "run" || (g.role === "proof" && g.ref && ((g.ref.place && /\.lean$/.test(g.ref.place.path || "")) || (g.ref.file && /\.lean\b/.test(String(g.ref.at || ""))))))); };
  // superseded drafts: an experiment whose plan stake (the stake its own choice, question and definition records name as
  // source, for at least half of them) is not frozen, while a frozen stake's head says in one sentence that it replaces
  // or supersedes that stake by name; and choice records with no proof or run behind them
  const { supersededExp } = supersession(m._g.rec.values(), tree);
  const setAside = (rid) => { const r = m._g.rec.get(rid); if (!r) return false; if (r._experiment && supersededExp.has(r._experiment)) return true; return r.kind === "choice" && !isResult(rid); };
  return { C, m, tree, forward, cfg, disputed, obsRe, help, helpOf, reties, isResult, supersededExp, setAside };
}

// one claim drilled and tied, ready for weighLeg; edit(D0) may change the drilled claim before the ties are read
export function prepareLeg(id, X, edit = null, D0pre = null) {
  const { C, m, tree, forward, cfg, disputed, obsRe, helpOf, reties } = X;
  const { byId } = C._c;
  let D0 = D0pre || drill(C, m, { claim: id, tree, forward, cfg });
  if (edit) D0 = edit(D0);
  const s = byId.get(id);
  const D = { ...D0, claim: { ...D0.claim, label: (s.native || {}).label || null, strength: s.strength || null, status: s.status || null, ownProofOrRun: (s.grounds || []).some((g) => g.role === "run" || (g.role === "proof" && g.ref && g.ref.place && /\.lean$/.test(g.ref.place.path || ""))) },
    derivations: uniq((s.grounds || []).filter((g) => g.ref && g.ref.place && /\.md$/.test(g.ref.place.path) && !(cfg.claim_source && g.ref.place.path === cfg.claim_source)).map((g) => g.ref.place.path)).length,
    observations: D0.evidence.filter((e) => !e.lean && byId.get(e.record) && obsRe.has((byId.get(e.record).about || {}).what)).length,
    waits: [id, ...D0.evidence.map((e) => e.record)].reduce((a, r) => a + ((disputed.byStatement.get(r) || []).length), 0) };
  D.ties = tiesOf({ claim: id, tasks: D0.claim.tasks, C, m, tree, cfg, help: helpOf(id, D0.claim.line), reties, towardOnly: !!X.towardOnly, notTie: X.notTie || null });
  D.replayed = replayOf(s, tree, cfg);
  D.waits += D.ties.statements.reduce((a, x) => a + ((disputed.byStatement.get(x.id) || []).length), 0);
  return { D, D0, s };
}
export const weighOpts = (X) => ({ cfg: X.cfg, cap: X.cfg.width_cap || 6, qualifiesSupport: X.cfg.qualifies_support !== false, isResult: X.isResult, setAside: X.cfg.set_aside_drafts === false ? null : X.setAside });

export function buildLegs({ C, m, v, tree, forward, config }) {
  const X = legContext({ C, m, tree, forward, config });
  const { cfg, helpOf, supersededExp } = X;
  const pre = cfg.claim_prefix || "";
  const onRoute = new Set(v.all.map((t) => t.id));
  const succ = new Map();
  for (const t of v.all) for (const r of t.requires) { if (!succ.has(r)) succ.set(r, []); succ.get(r).push(t.id); }
  const down = (ids) => { const s = new Set(), st = [...ids]; while (st.length) { const x = st.pop(); for (const y of succ.get(x) || []) if (!s.has(y)) { s.add(y); st.push(y); } } return s; };
  const { byId } = C._c;
  const claims = [...byId.keys()].filter((id) => id.startsWith(pre));
  const help = X.help;
  const legs = [];
  for (const id of claims) {
    const D0 = drill(C, m, { claim: id, tree, forward, cfg });
    const tasks = D0.claim.tasks.filter((t) => onRoute.has(t));
    if (!tasks.length) continue;
    const { D, s } = prepareLeg(id, X, null, D0);
    const w = weighLeg(D, weighOpts(X));
    const dt = down(tasks);
    const downstreamLegs = claims.filter((c) => c !== id && (byId.get(c).grounds || []).some((g) => g.role === "rests_on" && g.ref && g.ref.record === id)).length;
    legs.push({ claim: id, says: s.says, line: D0.claim.line, class: D0.claim.class, tasks, next: uniq(tasks.flatMap((t) => succ.get(t) || [])), ...w, tied: D.ties.statements, downstream: { tasks: dt.size, legs: downstreamLegs }, downstreamTasks: [...dt], help: helpOf(id, D0.claim.line) });
  }
  // downstream legs also through the route: claims tied to a task downstream of this leg's tasks
  const byTask = new Map(); for (const l of legs) for (const t of l.tasks) { if (!byTask.has(t)) byTask.set(t, []); byTask.get(t).push(l.claim); }
  for (const l of legs) l.downstream.legs += uniq(l.downstreamTasks.flatMap((t) => byTask.get(t) || [])).filter((c) => c !== l.claim).length;
  legs.sort((a, b) => ORDER.indexOf(a.colour) - ORDER.indexOf(b.colour) || b.downstream.legs - a.downstream.legs || a.claim.localeCompare(b.claim));
  const counts = {}; for (const l of legs) counts[l.colour] = (counts[l.colour] || 0) + 1;
  // the identifications table of the short chain's page, if the tree holds it: the test and the owning task
  const page = loadPage2(tree, config.chain2 || {});
  if (page) for (const l of legs) if (l.identified || l.colour === "grey") { const r = identificationOf(page, l); if (r) l.identification = { field: r.field, test: r.test, owner: r.gantt, page: page.page }; }
  const provedIdentified = legs.filter((l) => l.identified).length;
  return { supersededExperiments: [...supersededExp].sort(), target: v.target, legs, counts, provedIdentified, page: page ? page.page : null, helpFile: help ? cfg.weak_links || "weak_links.json" : null, rules: LEG_RULES };
}

export function renderWeak(W, { all = false, top = 40, runs = null } = {}) {
  const L = [];
  const tk = (ids) => ids.map((id) => (runs && runs.isRun(id) ? `${id} [${runs.best(id).proved ? "proved" : "run"}]` : id)).join(", ");
  L.push(`LEGS on the route to ${W.target}: ${W.legs.length} claims tied to a task it needs. ${Object.entries(W.counts).sort((a, b) => ORDER.indexOf(a[0]) - ORDER.indexOf(b[0])).map(([k, n]) => `${n} ${k}`).join(", ")}; of the thick green, ${W.provedIdentified} proved and identified.`);
  L.push("Rules (fixed, computed, not a judgment):", ...W.rules.map(([k, r]) => `  ${k}: ${r}`));
  L.push(W.helpFile ? `"What would help" is read from ${W.helpFile}: a reader's proposal, not a record.` : `"What would help": no weak_links.json; the slot is left for a reader's proposal (a derivation, a theorem, an experiment, an observation; the class it would move to; the downstream legs that move with it).`);
  const weak = W.legs.filter((l) => all || !/green/.test(l.colour));
  // tasks on the route with a run of a frozen stake (runs.mjs), each with its legs by colour as the rules weigh them
  const runIds = runs ? [...runs.byTask.keys()].filter((id) => runs.isRun(id)).sort() : [];
  if (runIds.length) {
    L.push("", `RUN ON THE ROUTE (${runIds.length}), each with its legs as the rules above weigh them:`);
    for (const id of runIds) {
      const ls = W.legs.filter((l) => l.tasks.includes(id));
      L.push(`  ${id}: ${runs.words(id)}`);
      L.push(`    legs: ${ls.map((l) => `${l.colour} ${l.claim}`).join("; ") || "no claim tied to it on the route"}`);
    }
  }
  const pid = W.legs.filter((l) => l.identified);
  if (pid.length) { L.push("", `PROVED AND IDENTIFIED (${pid.length}): the proved half carries the weight; the reading is named and owned by a task`); for (const l of pid) L.push(`  ${l.claim} → ${tk(l.tasks)} | ${(l.theorems || []).slice(0, 3).join(", ")}${l.identification ? ` | test: ${l.identification.test} | owner: ${l.identification.owner}` : ""}`); }
  L.push("", `WEAK LEGS, weakest first (red, amber with something against, amber, grey): ${weak.length}`);
  for (const l of weak.slice(0, top)) {
    L.push(`${l.colour.toUpperCase()}  ${l.claim}${l.line ? ` (line ${l.line})` : ""} → ${tk(l.tasks)} | ${l.why} | downstream: ${l.downstream.legs} legs, ${l.downstream.tasks} tasks`);
    L.push(`    ${l.says.length > 110 ? l.says.slice(0, 109) + "…" : l.says}`);
    L.push(`    has: ${hasLine(l.has)}`);
    if (l.identification) L.push(`    identified as ${l.identification.field} (${l.identification.page}): tested by ${l.identification.test}; owned by ${l.identification.owner}`);
    if (l.help) L.push(`    would help (a reader's proposal): ${["derivation", "theorem", "experiment", "observation"].map((k) => l.help[k] ? `${k}: ${typeof l.help[k] === "string" ? l.help[k] : JSON.stringify(l.help[k])}` : null).filter(Boolean).join("; ")}`);
    else L.push(`    would help: [derivation | theorem | experiment | observation] -> moves to ? ; carries ${l.downstream.legs} downstream legs`);
  }
  if (weak.length > top) L.push(`(+${weak.length - top} more; --json for all)`);
  return L;
}
