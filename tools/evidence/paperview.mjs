// --paper PAPER.md: the colour of every numbered result of a paper with result markers (appendix.mjs), weighed from the
// Study record written for it (id PREFIX.<kind>.<number>, config paper_statements). The leg rules (legs.mjs weighLeg) do
// the weighing; this view only says which grounds are checked and what a result rests on, by the rules below.
import path from "node:path";
import fs from "node:fs";
import { parsePaper, leanDecls, resolveDecl } from "./appendix.mjs";
import { legContext, prepareLeg, weighLeg, weighOpts, ORDER } from "./legs.mjs";
import { binders } from "./clusters.mjs";
import { isOwedTest, collectTests, texFields, comparedRead, testLine } from "./owed.mjs";

export const PAPER_RULES = [
  ["record", "a result's record is PREFIX.<kind>.<number> (kind: def, thm, prop, lemma, cor, rem, comp, rul, id, pred, conj; the number lower case, dots as underscores); a result with no record is red"],
  ["checked ground", "a proof ground on a Lean file is checked when its declaration (the name its place gives) stands in that file, or in the one file declaring it under that namespace, with no sorry in its code, and its module is in the root import list (appendix.mjs, the rule of Appendix F); the result's own checked grounds are its theorems"],
  ["proved input", "a rests_on record is a proved input when it is a proof or a definition with at least one proof ground and every proof ground checked, and, when it is itself a result of the paper, it weighs thick green and is not an identification; a proved input needs no evidence of its own, and its declarations join the theorems (folded) of a proof, of a definition stated in Lean and of an identification, never of a computation, a ruling or a definition not formalised; any other rests_on record is an input, weighed by the leg rules"],
  ["class", "the record's class is the words after \"class:\" in its native label; identification and ruling are grey classes (config legs.grey_classes), so an identification resting only on proved inputs is proved and identified (thick green, tagged id) and one with nothing proved under it is grey"],
  ["part", "a clause of a result split into a record of its own (PREFIX.<kind>.<number>.<part>, one claim for each record) is weighed alike and printed under its result; the result's colour is its own record's"],
  ["prediction", "a result of class prediction that is not itself a proof is grey: the claim until the measurement that decides it; its stakes (frozen, sealed, read) print beside it; a conjecture likewise, until the computation that decides it; a remark that is not a proof is grey: it states no result of its own"],
  ["tests", "under each identification, prediction and conjecture, its test (owed.mjs): what would decide it, registered or not, what is done so far, and a tag: test open, test registered, or test read: met | missed (a compared prediction's read from the paper's own words); an owed test is never a tie and changes no colour"],
  ["weighing", "then the leg rules, unchanged: thick green needs a checked theorem, no measured, ruled or owed Lean input, no input left and nothing against"],
];

const KIND = { Definition: "def", Theorem: "thm", Proposition: "prop", Lemma: "lemma", Corollary: "cor", Remark: "rem", Computation: "comp", Ruling: "rul", Identification: "id", Prediction: "pred", Conjecture: "conj" };
export const paperRecordId = (prefix, kind, number) => `${prefix}.${KIND[kind]}.${String(number).toLowerCase().replace(/\./g, "_")}`;
const classOf = (s) => ((/\bclass:\s*([^;]+)/.exec((s && s.native && s.native.label) || "") || [])[1] || "").trim() || null;

export function buildPaperColours({ C, m, tree, forward, config, paper }) {
  const text = fs.readFileSync(paper, "utf8");
  const P = parsePaper(text);
  const pc = config.paper_statements || {};
  const prefix = pc.prefix || "paper.clean";
  const acfg = config.appendix || {};
  const L = leanDecls(tree, acfg);
  const rootText = (() => { try { return fs.readFileSync(path.join(tree, acfg.lean_root || "lean/CIRISHolon.lean"), "utf8"); } catch { return ""; } })();
  const inRoot = (mod) => new RegExp(`^import CIRISHolon\\.${mod.replace(/\./g, "\\.")}\\s*$`, "m").test(rootText);
  const leanDir = acfg.lean_dir || "lean/CIRISHolon";
  // a result's links to the claims it supports are its own content, not support for it: ties count toward it only
  // an owed test (owed.mjs) says what would decide a result, not that it has: it is never a tie, for or against
  const X = { ...legContext({ C, m, tree, forward, config }), towardOnly: true, notTie: (id) => isOwedTest(C._c.byId.get(id)) };
  const { byId } = C._c;
  const greyRe = new RegExp(X.cfg.grey_classes || "theory|definition|ruled|ruling|identification", "i");
  // a proof ground: its declaration, checked or not, and why
  const nameOf = (pl) => { const at = String(pl.at || ""); const m1 = /\b(?:theorems?|lemmas?|defs?|abbrev|structure|instance|inductive|class)\s+([A-Za-z_][\w.'!?]*)/.exec(at) || /^\s*([A-Za-z_][\w.'!?]*)/.exec(at.split(",")[0]); return m1 ? m1[1] : null; };
  const checkGround = (pl) => {
    const name = nameOf(pl), rel = path.relative(leanDir, pl.path || "");
    if (!name || rel.startsWith("..")) return { theorem: name || pl.path, at: null, why: name ? `not under ${leanDir}` : "no declaration named in its place" };
    const mod = rel.replace(/\.lean$/, "").split(path.sep).join(".");
    const d = resolveDecl(L, `${mod}.${name.split(".").pop()}`);
    const theorem = `${mod}.${name.split(".").pop()}`;
    if (!d.decl) return { theorem, at: null, why: d.why || "not declared" };
    if (/\bsorry\b/.test(d.decl.body)) return { theorem, at: null, why: "sorry in its code" };
    if (!inRoot(d.module)) return { theorem, at: null, why: `module ${d.module} not in the root import list` };
    return { theorem, at: `${d.file.rel}:${d.decl.line}`, module: d.module };
  };
  const proofGrounds = (s) => (s.grounds || []).filter((g) => g.role === "proof" && g.ref && g.ref.place && /\.lean$/.test(g.ref.place.path || "")).map((g) => checkGround(g.ref.place));
  const restsOn = (s) => (s.grounds || []).filter((g) => g.role === "rests_on" && g.ref && g.ref.record).map((g) => g.ref.record);
  const leanInputs = (at) => { try { return binders(tree, at).map((b) => { const k = (X.cfg.lean_inputs || {})[b.type.split(".").pop()]; return k ? { ...b, kind: k } : null; }).filter(Boolean); } catch { return []; } };
  const memo = new Map(), busy = new Set();
  const isProvedInput = (rid) => {
    const s = byId.get(rid); if (!s || !["proof", "definition"].includes(s.kind)) return false;
    const gs = proofGrounds(s); if (!gs.length || gs.some((g) => !g.at)) return false;
    if (rid.startsWith(`${prefix}.`)) { const w = weigh(rid); return !!w && w.colour === "thick green" && !w.identified; }
    return true;
  };
  function weigh(rid) {
    if (memo.has(rid)) return memo.get(rid);
    if (busy.has(rid)) return null; // a cycle: the inner call reads it as not proved
    busy.add(rid);
    const s = byId.get(rid);
    let out;
    if (!s) out = { colour: "red", why: "no record", theorems: [], has: null };
    else {
      const cls = classOf(s);
      const own = proofGrounds(s).map((g) => ({ ...g, inputs: g.at ? leanInputs(g.at) : [], corollaries: [] }));
      const proved = restsOn(s).filter(isProvedInput);
      // folded as theorems only into a proof, a definition stated in Lean, or an identification (proved and identified);
      // a computation, a ruling or a definition not formalised only needs no evidence for them
      const folds = s.kind === "proof" || (s.kind === "definition" && own.length > 0) || /identification/.test(cls || "");
      const folded = !folds ? [] : proved.flatMap((id) => proofGrounds(byId.get(id)).map((g) => ({ ...g, inputs: leanInputs(g.at), corollaries: [], by: `rests_on ${id}` })));
      const edit = (D0) => ({ ...D0, claim: { ...D0.claim, class: cls }, proof: { ...D0.proof, theorems: [...own, ...folded], inputs: D0.proof.inputs.filter((i) => !proved.includes(i.record)) }, evidence: D0.evidence.filter((e) => !proved.includes(e.record)) });
      const { D } = prepareLeg(rid, X, edit);
      const w = weighLeg(D, weighOpts(X));
      out = { ...w, class: cls, ownChecked: own.filter((g) => g.at).length, ownUnchecked: own.filter((g) => !g.at).map((g) => `${g.theorem} (${g.why})`), provedInputs: proved, otherInputs: restsOn(s).filter((x) => !proved.includes(x)) };
      if (/prediction|conjecture/.test(cls || "") && s.kind !== "proof") out = { ...out, colour: "grey", identified: false, why: /conjecture/.test(cls) ? "a conjecture: the claim until the computation that decides it" : "a prediction: the claim until the measurement that decides it" };
      if (/remark/.test(cls || "") && s.kind !== "proof") out = { ...out, colour: "grey", identified: false, why: "a remark: it states no result of its own" };
      void greyRe;
    }
    busy.delete(rid);
    memo.set(rid, out);
    return out;
  }
  const textLines = text.split("\n");
  const testsByRecord = new Map();
  for (const t of collectTests(m._g.rec)) for (const x of t.tests) { if (!testsByRecord.has(x)) testsByRecord.set(x, []); testsByRecord.get(x).push(t); }
  const rows = P.results.map((r) => {
    const id = paperRecordId(prefix, r.kind, r.number);
    const w = weigh(id);
    // a part: a statement PREFIX.<kind>.<number>.<part>, a clause of the result split into a record of its own
    const parts = [...byId.keys()].filter((k) => k.startsWith(`${id}.`) && byId.get(k).type === "statement").sort().map((k) => ({ record: k, ...weigh(k) }));
    // its tests (owed.mjs), and for a prediction compared with a measurement, the read the paper gives
    const tests = /^(id|pred|conj):/.test(r.label) ? (testsByRecord.get(id) || []) : [];
    const read = /^pred:/.test(r.label) && !tests.length ? comparedRead(texFields(textLines, r.line)) : null;
    const testTag = tests.length ? [...new Set(tests.map((t) => t.tag))].join(", ") : read ? read.tag : /^(id|pred|conj):/.test(r.label) ? "no test on record" : null;
    return { label: r.label, ref: `${r.kind} ${r.number}`, name: r.name, mark: r.mark, record: id, lean: r.lean.length, stakes: r.stake, ...w, parts, tests, read, testTag };
  });
  const counts = {}; for (const r of rows) counts[r.colour] = (counts[r.colour] || 0) + 1;
  const provedRows = rows.filter((r) => r.mark === "✓" && r.lean > 0);
  return { paper, prefix, notes: P.notes, rows, counts, proved: { total: provedRows.length, thick: provedRows.filter((r) => r.colour === "thick green" && !r.identified).length }, rules: PAPER_RULES };
}

export function renderPaperColours(V, { all = true } = {}) {
  const L = [];
  const tally = (rs) => { const c = {}; for (const r of rs) { const k = r.identified ? "thick green (proved and identified)" : r.colour; c[k] = (c[k] || 0) + 1; } return Object.entries(c).sort((a, b) => ORDER.indexOf(a[0].replace(/ \(.*$/, "")) - ORDER.indexOf(b[0].replace(/ \(.*$/, ""))).map(([k, n]) => `${n} ${k}`).join(", "); };
  L.push(`PAPER ${V.paper}: ${V.rows.length} numbered results, weighed from the records ${V.prefix}.*. ${tally(V.rows)}.`);
  L.push(`Proved and checked in Lean (mark ✓ and a lean: field): ${V.proved.thick} of ${V.proved.total} thick green.`);
  L.push("Rules (fixed, computed, not a judgment):", ...V.rules.map(([k, r]) => `  ${k}: ${r}`));
  for (const n of V.notes) L.push(`  note: ${n}`);
  const line = (r) => `  ${r.label.padEnd(10)} ${r.mark || "-"} ${(r.identified ? "thick green, id" : r.colour).padEnd(15)}${r.testTag ? ` [${r.testTag}]` : ""} ${r.record} | ${r.name} | ${r.why}${r.ownUnchecked && r.ownUnchecked.length ? ` | unchecked: ${r.ownUnchecked.join(", ")}` : ""}${r.otherInputs && r.otherInputs.length ? ` | inputs: ${r.otherInputs.join(", ")}` : ""}`;
  const groups = [
    ["PROVED BY CHECKED LEAN (✓ with Lean declarations)", (r) => r.mark === "✓" && r.lean > 0],
    ["COMPUTATIONS (◇)", (r) => /^comp:/.test(r.label)],
    ["RULINGS AND DEFINITIONS NOT FORMALISED", (r) => /^rul:/.test(r.label) || (/^def:/.test(r.label) && !r.lean)],
    ["IDENTIFICATIONS", (r) => /^id:/.test(r.label)],
    ["PREDICTIONS AND CONJECTURES (not proofs)", (r) => /^(pred|conj):/.test(r.label) && !(r.mark === "✓" && r.lean > 0)],
    ["REMARKS", (r) => /^rem:/.test(r.label)],
  ];
  const seen = new Set();
  for (const [title, f] of groups) {
    const rs = V.rows.filter((r) => !seen.has(r.label) && f(r)); rs.forEach((r) => seen.add(r.label));
    if (!rs.length) continue;
    L.push("", `${title}: ${rs.length}; ${tally(rs)}`);
    for (const r of all ? rs : rs.filter((x) => x.colour !== "thick green")) { L.push(line(r)); for (const t of r.tests || []) L.push(`  ${"".padEnd(10)}   ${t.id === `${r.record.replace(/\.(id|pred|conj)\./, ".test.$1_")}` ? "" : `${t.id}: `}${/^read/.test(t.state) ? `test read: ${t.F.WHAT || t.says}; ${t.done.join("; ")}` : testLine(t)}`); if (r.read) L.push(`  ${"".padEnd(10)}   test read: measured ${r.read.measured || "-"}; as registered or reported: ${r.read.words}`); for (const q of r.parts || []) L.push(`  ${"".padEnd(10)}   part: ${(q.identified ? "thick green, id" : q.colour).padEnd(15)} ${q.record} | ${q.why}`); }
  }
  const rest = V.rows.filter((r) => !seen.has(r.label));
  if (rest.length) { L.push("", `OTHER: ${rest.length}`); for (const r of rest) L.push(line(r)); }
  return L;
}
