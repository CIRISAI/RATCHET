// Owed tests: what would decide each reading, prediction and conjecture of a paper with result markers, and what the
// tree still owes besides (Lean statements with sorry in draft files outside the root). The tests are Study records
// (PREFIX.test.*, written by study/forward/paper.clean/make_records.mjs): a question held open, kind question, strength
// open, with a `tests` link to the result it decides; or, for a test already met by a proof, a proof. This module reads
// them back for --paper (a test line and a test tag under each identification and prediction) and --owed (every owed
// test, grouped MATH, COMPUTATION, MEASUREMENT). Nothing here weighs a leg: an open test turns nothing amber or red.
import fs from "node:fs";
import path from "node:path";
import { parsePaper, leanDecls } from "./appendix.mjs";

export const OWED_RULES = [
  ["owed test", "a statement whose native label starts \"owed test\" (make_records.mjs writes them as PREFIX.test.<kind>_<number>[.<part>]): kind question, strength open, or kind proof when a proof already meets it; its `tests` link names the result it decides"],
  ["fields", "its `when` holds WHAT, CONFIRMS, KILLS, DECIDED BY and REGISTERED, each a labelled sentence; its native label holds the group (math: a Lean statement not yet proved; computation: a run on the engine; measurement: an experiment on nature) and the state"],
  ["state", "open: no registration decides it; registered: a frozen stake decides it and is not read (a sealed one by its question only); read: met or missed, from a proof or a read registration"],
  ["done so far", "its grounds whose how starts \"done:\": a proved or run part of the test, on record already; \"owed:\" names the part still owed, \"slot:\" a file the generator waits for"],
  ["rests on it", "the tested result and every result of the paper whose marker uses it, at any depth"],
  ["leg rule", "unchanged: no colour is computed here, and the --paper colours are the leg rules' alone"],
];

// the fields of a LaTeX result, \emph{Name:} value, read from its opening line to its \end
export function texFields(lines, line) {
  const out = [];
  for (let i = line - 1; i < lines.length; i++) { if (i > line - 1 && /^\s*\\end\{/.test(lines[i])) break; if (!/^\s*%/.test(lines[i])) out.push(lines[i]); }
  const text = out.join(" ");
  const F = {};
  const re = /\\emph\{([^{}]*?):\}/g;
  const hits = [...text.matchAll(re)];
  hits.forEach((h, k) => { const end = k + 1 < hits.length ? hits[k + 1].index : text.length; F[h[1].trim()] = plainTex(text.slice(h.index + h[0].length, end)); });
  return F;
}
export function plainTex(s) {
  let x = String(s).replace(/\\end\{\w+\}[\s\S]*$/, "").replace(/\\\\\s*$/, "").replace(/\\\\/g, " ");
  for (let k = 0; k < 4; k++) x = x.replace(/\\(?:mbox|textit|emph|textbf|texttt|path|operatorname)\{([^{}]*)\}/g, "$1");
  x = x.replace(/\\textsuperscript\{([^{}]*)\}/g, "^$1").replace(/\{\\times\}/g, "×").replace(/\\times/g, "×").replace(/\\sqrt\s*\{([^{}]*)\}/g, "√$1").replace(/\\sqrt\s*/g, "√")
    .replace(/\\pm/g, "±").replace(/\\pi/g, "π").replace(/\\rho_\\Lambda/g, "ρ_Λ").replace(/\\Lambda/g, "Λ").replace(/\\ell/g, "ℓ").replace(/\\eta/g, "η").replace(/\\omega/g, "ω").replace(/\\tan\\beta/g, "tan β").replace(/\\beta/g, "β")
    .replace(/\\Delta/g, "Δ").replace(/\\big|\\Big/g, "").replace(/\\mbox/g, "").replace(/\\%/g, "%").replace(/\\,/g, " ").replace(/\\[\[\]]/g, "").replace(/\\allowbreak\{\}/g, "").replace(/\$/g, "").replace(/[{}]/g, "");
  return x.replace(/\s+/g, " ").trim().replace(/\s+([,;.])/g, "$1");
}

const LABELS = ["WHAT", "CONFIRMS", "KILLS", "DECIDED BY", "REGISTERED"];
export function whenFields(when) {
  const F = {};
  const re = new RegExp(`\\b(${LABELS.join("|")}):\\s`, "g");
  const hits = [...String(when || "").matchAll(re)];
  hits.forEach((h, k) => { const end = k + 1 < hits.length ? hits[k + 1].index : String(when).length; F[h[1]] = String(when).slice(h.index + h[0].length, end).trim().replace(/\s*(Written|Stated) .*$/, "").replace(/\.$/, ""); });
  return F;
}
const labelOf = (s) => String((s && s.native && s.native.label) || "");
export const isOwedTest = (s) => !!s && s.type === "statement" && /^owed test\b/.test(labelOf(s));
export function testState(s) {
  const L = labelOf(s);
  const g = (/\bgroup:\s*([^;]+)/.exec(L) || [])[1] || "";
  const st = ((/\bstate:\s*([^;]+)/.exec(L) || [])[1] || "open").trim();
  return { groups: g.split(/\s*,\s*/).map((x) => x.trim()).filter(Boolean), state: st };
}
export const tagOf = (state) => (/^read/.test(state) ? `test ${state.replace(/^read\s*/, "read: ").replace(/:\s*:/, ":")}` : `test ${state}`);

// every owed test in the stores, with its fields, the result it tests and what it has done so far
export function collectTests(recs) {
  const all = [...recs.values()];
  const testsOf = new Map(); // test id -> tested record ids
  for (const l of all) if (l.type === "link" && l.relation === "tests" && l.from && l.to) { if (!testsOf.has(l.from.record)) testsOf.set(l.from.record, []); testsOf.get(l.from.record).push(l.to.record); }
  return all.filter(isOwedTest).map((s) => {
    const F = whenFields(s.when);
    const { groups, state } = testState(s);
    // done grounds that differ only in the Lean name they lead with print once, the names joined
    const done = [], byTail = new Map();
    for (const g of (s.grounds || []).filter((x) => /^done:/.test(x.how || ""))) {
      const h = g.how.replace(/^done:\s*/, ""), m = /^([A-Z][\w']*\.[\w'.!?]+), ([\s\S]*)$/.exec(h);
      if (!m) { done.push(h); continue; }
      if (!byTail.has(m[2])) { byTail.set(m[2], []); done.push({ tail: m[2] }); }
      byTail.get(m[2]).push(m[1]);
    }
    for (let k = 0; k < done.length; k++) if (typeof done[k] === "object") done[k] = `${byTail.get(done[k].tail).join(", ")}: ${done[k].tail}`;
    const slots = (s.grounds || []).filter((g) => /^slot:/.test(g.how || "")).map((g) => g.how.replace(/^slot:\s*/, ""));
    const owedHalf = (s.grounds || []).filter((g) => /^owed:/.test(g.how || "")).map((g) => g.how.replace(/^owed:\s*/, ""));
    const reg = (s.grounds || []).filter((g) => /^registered:/.test(g.how || "")).map((g) => g.how.replace(/^registered:\s*/, ""));
    return { id: s.id, says: s.says, kind: s.kind, about: s.about && s.about.name, groups, state, tag: tagOf(state), F, done, slots, owedHalf, reg, tests: testsOf.get(s.id) || [] };
  }).sort((a, b) => a.id.localeCompare(b.id, "en", { numeric: true }));
}

export function testLine(t) {
  const F = t.F;
  return `test owed: ${F.WHAT || t.says}; decided by ${F["DECIDED BY"] || "-"}; confirmed by ${F.CONFIRMS || "-"}; killed by ${F.KILLS || "-"}; registered: ${t.reg.length ? t.reg.join("; ") : "not registered"}; done so far: ${t.done.length ? t.done.join("; ") : "nothing on record"}${t.owedHalf.length ? `; still owed: ${t.owedHalf.join("; ")}` : ""}${t.slots.length ? `; waiting: ${t.slots.join("; ")}` : ""}`;
}

// a compared prediction's read, from the paper's own words (no record: the paper reads it)
export function comparedRead(F) {
  const w = F["As registered or reported"] || "";
  if (!w) return null;
  const after = /after (the|these) (measurement|data)|found after|count as zero|by hand after/i.test(w);
  const missed = /\bmissed\b/i.test(w) && !/^met\b/i.test(w);
  return { tag: `test read: ${missed ? "missed" : "met"}${after ? " (after the data)" : ""}`, words: w, measured: F.Measured || "" };
}

// the paper's results that rest on a result, any depth, by the markers' uses
export function restsOnIt(results) {
  const users = new Map();
  for (const r of results) for (const u of r.uses) { if (!users.has(u)) users.set(u, []); users.get(u).push(r.label); }
  return (label) => { const seen = new Set(), st = [label]; while (st.length) { const x = st.pop(); for (const y of users.get(x) || []) if (!seen.has(y)) { seen.add(y); st.push(y); } } return [...seen]; };
}

// Lean statements with sorry in a file outside the root import list, whose name no root module proves
export function draftOwed(tree, acfg = {}) {
  const L = leanDecls(tree, acfg);
  const rootText = (() => { try { return fs.readFileSync(path.join(tree, acfg.lean_root || "lean/CIRISHolon.lean"), "utf8"); } catch { return ""; } })();
  const inRoot = (mod) => new RegExp(`^import CIRISHolon\\.${mod.replace(/\./g, "\\.")}\\s*$`, "m").test(rootText);
  const provedElsewhere = (name, self) => (L.byName.get(name) || []).filter((m) => m !== self).map((m) => ({ m, d: L.files.get(m).decls.get(name) })).filter((x) => !/\bsorry\b/.test(x.d.body));
  const out = [];
  for (const [mod, f] of L.files) {
    if (inRoot(mod)) continue;
    for (const [name, d] of f.decls) {
      if (!/\bsorry\b/.test(d.body) || !/^\s*(theorem|lemma)\b/m.test(d.body.split("\n")[0].replace(/^\s*(private|protected|noncomputable)\s+/, ""))) continue;
      const other = provedElsewhere(name, mod);
      out.push({ file: f.rel, module: mod, name, line: d.line, provedIn: other.map((x) => `${x.m}${inRoot(x.m) ? "" : " (not in the root)"}`) });
    }
  }
  return out.sort((a, b) => a.file.localeCompare(b.file) || a.line - b.line);
}

export function buildOwed({ recs, prefix = "paper.clean", paper = null, tree, acfg = {} }) {
  let results = [], ids = new Map();
  if (paper) {
    results = parsePaper(fs.readFileSync(paper, "utf8")).results;
    const KIND = { Definition: "def", Theorem: "thm", Proposition: "prop", Lemma: "lemma", Corollary: "cor", Remark: "rem", Computation: "comp", Ruling: "rul", Identification: "id", Prediction: "pred", Conjecture: "conj" };
    for (const r of results) ids.set(`${prefix}.${KIND[r.kind]}.${r.number.toLowerCase().replace(/\./g, "_")}`, r);
  }
  const rests = restsOnIt(results);
  let tests = collectTests(recs);
  if (paper) tests = tests.filter((t) => t.tests.some((x) => ids.has(x)));
  for (const t of tests) {
    const tested = t.tests.map((x) => ids.get(x)).filter(Boolean);
    t.tested = tested.map((r) => `${r.kind} ${r.number}${r.name ? ` (${r.name})` : ""}`);
    t.testedLabels = tested.map((r) => r.label);
    t.restsOn = [...new Set(tested.flatMap((r) => rests(r.label)))].sort((a, b) => a.localeCompare(b, "en", { numeric: true }));
  }
  const groups = ["math", "computation", "measurement"].map((g) => ({ group: g, tests: tests.filter((t) => t.groups.includes(g) && !/^read/.test(t.state)) }));
  const met = tests.filter((t) => /^read/.test(t.state));
  return { paper, prefix, tests, groups, met, drafts: draftOwed(tree, acfg), rules: OWED_RULES };
}

export function renderOwed(V) {
  const L = [];
  const n = (g) => V.groups.find((x) => x.group === g).tests.length;
  L.push(`OWED TESTS${V.paper ? ` of ${path.basename(V.paper)}` : " across the stores"}: ${V.tests.length} test records; owed: ${n("math")} math, ${n("computation")} computation, ${n("measurement")} measurement (a test with two parts counts in both); already read: ${V.met.length}. Records ${V.prefix}.test.*.`);
  L.push("Rules (fixed, computed, not a judgment):", ...V.rules.map(([k, r]) => `  ${k}: ${r}`));
  const head = { math: "MATH (decidable by a proof: a Lean statement not yet proved)", computation: "COMPUTATION (a run on the engine, registered or not)", measurement: "MEASUREMENT (nature: which experiment)" };
  for (const g of V.groups) {
    const reg = g.tests.filter((t) => t.state === "registered").length;
    L.push("", `${head[g.group]}: ${g.tests.length}; ${reg} registered, ${g.tests.length - reg} not registered`);
    for (const t of g.tests) {
      L.push(`  ${t.id} [${t.tag}] tests ${t.tested.join(", ") || t.tests.join(", ")}`);
      L.push(`      what: ${t.F.WHAT || t.says}`);
      if (t.F["DECIDED BY"]) L.push(`      decided by: ${t.F["DECIDED BY"]}`);
      L.push(`      settles: confirmed by ${t.F.CONFIRMS || "-"}; killed by ${t.F.KILLS || "-"}`);
      L.push(`      registered: ${t.reg.length ? t.reg.join("; ") : "not registered"}`);
      if (t.done.length) L.push(`      done so far: ${t.done.join("; ")}`);
      if (t.owedHalf.length) L.push(`      still owed: ${t.owedHalf.join("; ")}`);
      if (t.slots.length) L.push(`      waiting: ${t.slots.join("; ")}`);
      L.push(`      rests on it: ${[...t.testedLabels, ...t.restsOn].join(", ") || "-"}`);
    }
  }
  if (V.met.length) { L.push("", `ALREADY READ: ${V.met.length}`); for (const t of V.met) L.push(`  ${t.id} [${t.tag}] tests ${t.tested.join(", ")}: ${t.F.WHAT || t.says}; ${t.done.join("; ")}`); }
  const open = V.drafts.filter((d) => !d.provedIn.length);
  L.push("", `MATH, ALSO IN THE TREE (theorems with sorry in Lean files outside the root import list): ${V.drafts.length}, of them ${open.length} not proved under the same name in another file`);
  const byFile = new Map(); for (const d of V.drafts) { if (!byFile.has(d.file)) byFile.set(d.file, []); byFile.get(d.file).push(d); }
  for (const [f, ds] of byFile) { const o = ds.filter((d) => !d.provedIn.length); L.push(`  ${f}: ${ds.length} with sorry; ${o.length} owed: ${o.map((d) => d.name).join(", ") || "none"}${ds.length > o.length ? `; proved elsewhere: ${ds.filter((d) => d.provedIn.length).map((d) => `${d.name} (${d.provedIn.join(", ")})`).join(", ")}` : ""}`); }
  return L;
}
