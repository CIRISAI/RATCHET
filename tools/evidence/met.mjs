// MET, by rule and checked by code. A task is MET when (a) it is RUN (runs.mjs), (b) its results carry the independent
// read, and (c) every clause of its plan row is tied, in met.json, to what covers it, and every tie checks: a Lean
// declaration that exists in the named file in a tree given with no sorry in its code, a file in its tree's root
// import list with no sorry, a rule the results answer, a gate green in the run's gate table, or a file that exists.
// The ties are written by reading; the checks are mechanical. A clause with no tie, or with a tie that fails, is OWED.
import fs from "node:fs";
import path from "node:path";

export const MET_RULES = {
  met: "RUN, the results carry the independent read, and every clause of the plan row is tied in met.json and every tie checks; else the task stays RUN and each clause not covered prints as OWED with its words",
  clause: "a clause is the row's own words: it must occur in the plan row (whitespace and code marks aside), or it is OWED as not in the row",
  lean: "lean/CIRISHolon/F.lean#name: a declaration (theorem, lemma, def, abbrev, structure, inductive, instance) of that name in F.lean in the first tree given that holds F.lean, with no sorry in its code (comments stripped) up to the next declaration",
  root: "root:lean/CIRISHolon/F.lean: F.lean is imported by lean/CIRISHolon.lean of the tree that holds it, and its code holds no sorry",
  rule: "rule:NAME: the run's results give the stake's rule NAME an answer in the stake's words",
  gate: "gate:ID: the run's gate table holds ID, gating and green",
  file: "file:PATH: the file exists in a tree given",
};

const norm = (s) => String(s).replace(/`/g, "").replace(/\s+/g, " ").trim();
const stripComments = (t) => t.replace(/\/-[\s\S]*?-\//g, (m) => m.replace(/[^\n]/g, " ")).replace(/--[^\n]*/g, "");
const DECL = /^\s*(?:@\[[^\]]*\]\s*)?(?:private\s+|protected\s+)?(?:noncomputable\s+)?(?:theorem|lemma|def|abbrev|structure|inductive|instance|class)\s+([A-Za-z_][\w.'!?]*)/;

export function readMet(file) { try { return JSON.parse(fs.readFileSync(file, "utf8")); } catch { return null; } }

function inTrees(trees, rel) { for (const t of trees) { const p = path.join(t.dir, rel); if (fs.existsSync(p)) return { tree: t, abs: p }; } return null; }

export function checkLean(trees, rel, name) {
  const f = inTrees(trees, rel);
  if (!f) return { ok: false, why: `${rel} is in no tree given` };
  const code = stripComments(fs.readFileSync(f.abs, "utf8")).split("\n");
  const at = code.findIndex((l) => { const m = DECL.exec(l); return m && m[1].split(".").pop() === name; });
  if (at < 0) return { ok: false, why: `no declaration ${name} in ${rel} (${f.tree.label})` };
  let end = code.length; for (let k = at + 1; k < code.length; k++) if (DECL.test(code[k]) || /^\s*(end|namespace|section)\b/.test(code[k])) { end = k; break; }
  const body = code.slice(at, end).join("\n");
  if (/\bsorry\b/.test(body)) return { ok: false, why: `${name} at ${rel}:${at + 1} holds sorry` };
  return { ok: true, at: `${name} (${path.basename(rel)}:${at + 1}, ${f.tree.label})` };
}
export function checkRoot(trees, rel) {
  const f = inTrees(trees, rel);
  if (!f) return { ok: false, why: `${rel} is in no tree given` };
  const mod = rel.replace(/^lean\//, "").replace(/\.lean$/, "").split("/").join(".");
  const root = path.join(f.tree.dir, "lean", "CIRISHolon.lean");
  const imported = fs.existsSync(root) && new RegExp(`^import ${mod.replace(/\./g, "\\.")}\\s*$`, "m").test(fs.readFileSync(root, "utf8"));
  if (!imported) return { ok: false, why: `${mod} is not in the root import list of ${f.tree.label}` };
  if (/\bsorry\b/.test(stripComments(fs.readFileSync(f.abs, "utf8")))) return { ok: false, why: `${rel} holds sorry` };
  return { ok: true, at: `${rel}, imported by the root (${f.tree.label})` };
}

// one task: its ties checked against the run r (the best run of the task) and its plan row text
export function metOf(id, { M, run, row, trees }) {
  const ties = (M && M.tasks && M.tasks[id]) || null;
  const out = { id, tied: !!ties, clauses: [], run: !!(run && run.run), independent: !!(run && run.independent.length) };
  if (!ties) { out.met = false; out.why = "no clauses tied in met.json"; return out; }
  const rowN = row ? norm(row) : null;
  for (const c of ties) {
    const checks = (c.by || []).map((b) => {
      let k;
      if (/^rule:/.test(b)) { const n = b.slice(5); const a = run && run.answers.find((x) => x.rule === n); k = a && a.answer ? { ok: true, at: `${n} ${a.answer}` } : { ok: false, why: `rule ${n} has no answer in the results` }; }
      else if (/^gate:/.test(b)) { const n = b.slice(5); const g = run && run.gates.gates.find((x) => x.id === n); k = g && g.gating && g.status === "green" ? { ok: true, at: `${n} green` } : { ok: false, why: g ? `gate ${n} is ${g.gating ? g.status || "without a status" : "not gating"}` : `no gate ${n} in the gate table` }; }
      else if (/^root:/.test(b)) k = checkRoot(trees, b.slice(5));
      else if (/^file:/.test(b)) { const f = inTrees(trees, b.slice(5)); k = f ? { ok: true, at: `${b.slice(5)} (${f.tree.label})` } : { ok: false, why: `${b.slice(5)} is in no tree given` }; }
      else if (b.includes("#")) { const [rel, name] = b.split("#"); k = checkLean(trees, rel, name); }
      else k = { ok: false, why: `tie "${b}" has no known form` };
      return { by: b, ...k };
    });
    const inRow = rowN === null ? null : rowN.includes(norm(c.clause));
    const covered = inRow !== false && checks.length > 0 && checks.every((x) => x.ok);
    out.clauses.push({ clause: c.clause, note: c.note || null, inRow, checks, covered });
  }
  out.owed = out.clauses.filter((c) => !c.covered);
  out.met = out.run && out.independent && out.clauses.length > 0 && !out.owed.length;
  out.why = out.met ? null : [!out.run ? "not run" : null, out.run && !out.independent ? "no independent read in its results" : null, out.owed.length ? `${out.owed.length} clause${out.owed.length === 1 ? "" : "s"} owed` : null].filter(Boolean).join("; ");
  return out;
}

export function renderMet(x, { indent = "  " } = {}) {
  if (!x || !x.tied) return [`${indent}MET: no clauses tied in met.json`];
  const L = [`${indent}${x.met ? "MET" : `NOT MET (${x.why})`}: ${x.clauses.length - x.owed.length} of ${x.clauses.length} clauses of the plan row covered`];
  for (const c of x.clauses) {
    if (c.covered) L.push(`${indent}  covered: "${c.clause}" by ${c.checks.map((k) => k.at).join("; ")}${c.note ? ` [${c.note}]` : ""}`);
    else L.push(`${indent}  OWED: "${c.clause}"${c.inRow === false ? " (these words are not in the plan row)" : ""}${c.checks.filter((k) => !k.ok).map((k) => `; ${k.why}`).join("")}${c.note ? ` [${c.note}]` : ""}`);
  }
  return L;
}
