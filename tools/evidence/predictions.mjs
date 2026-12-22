// --predictions: every frozen stake not yet read, with what it predicts, when it was frozen, and what a hit or a miss
// would mean, in the stake's own words. A stake whose head says it is blind or holds sealed values is listed from its
// head only and never opened further. Drafts, pre-freeze copies, reviews and superseded versions are not stakes.
import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { runNames, planStem } from "./runs.mjs";

const uniq = (a) => [...new Set(a)];
const clean = (s) => String(s ?? "").replace(/\*\*?|`/g, "").replace(/\s+/g, " ").trim();
const cut = (s, n) => { s = clean(s); return s.length > n ? s.slice(0, s.lastIndexOf(" ", n - 1) > n * 0.6 ? s.lastIndexOf(" ", n - 1) : n - 1) + "…" : s; };

export const PREDICTION_RULES = {
  stake: "a file named *STAKE*.md under conformance/ or engine/, not in a pre-freeze, draft, review or archive folder and not a draft, reviewed copy or numbered version (_V1)",
  frozen: "its first 15 lines say FROZEN (the date beside it is the freeze date). If they also say DRAFT (in capitals), not frozen, not yet frozen or not reviewed, it is frozen only with an act of freezing (FROZEN in capitals on its title line, a line opening FROZEN or Status: FROZEN, or frozen on, by or under the lead's word or approval: the draft words then name the text frozen); without one it is a draft, listed under NOT FROZEN",
  kind: "NATURE when the sections that decide it (headings saying branch, outcome, test, kill, decided or settled) name a measurement of nature: a word of config predictions.nature_words (an experiment, a survey, a dataset, a collaboration's result, a constant's measured value); otherwise INSTRUMENT (decided by a run of the kernel, Lean, the engine or a replay)",
  read: "a file in its folder whose name starts with its stem and says RESULT or _READ, a folder <stem>_runs/ or <stem>/ holding a file that says RESULT, a Study experiment that names it as its plan, or a comparison citing it that is met or missed",
  blind: "its head says blind or holds sealed values: listed from its head only, contents not opened",
  comparisons: "a comparison record sealed before its read whose state is not_run, unfinished or planned (scored and void ones are read or withdrawn)",
};
export const NATURE_WORDS = ["arXiv","NuFIT","PDG","CODATA","Planck 2018","Planck PR3","Planck PR4","Planck data","DESI","KATRIN","JUNO","DUNE","Hyper-K","Euclid","LHAASO","Fermi-LAT","collaboration","survey","experiment","experiments","dataset","searches","measured value","measured ratio","measured mass","observed"]; // "Planck" alone is also a unit (the Planck length); "measurement" alone is also the instrument's
// the act of freezing: FROZEN in capitals on the title line, a line that opens with FROZEN or "Status: FROZEN", or
// "frozen on/by/under the (research) lead's word or approval". A draft's number beside it names the text that was frozen.
const FREEZE_ACT = (lines) => /\bFROZEN\b/.test(lines.find((l) => /^#\s/.test(l)) || "") || lines.slice(0, 15).some((l) => /^\W*(status:\s*)?FROZEN\b/i.test(l.trim()) || /\bfrozen (on|by|under) the (research )?lead'?s\b/i.test(l));
const NOT_FROZEN = /\bDRAFT\b|\bnot (yet )?frozen\b|\bnot reviewed\b/;
const NOT_FROZEN_I = /\bnot (yet )?frozen\b|\bnot reviewed\b/i;
const esc = (w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

// the sections that decide a stake, and the first measurement of nature they name
export function kindOf(lines, words = NATURE_WORDS) {
  const re = new RegExp(`(?<![\\w-])(${words.map(esc).join("|")})(?![\\w-])`, "i");
  let inDec = false, decLines = 0;
  for (let i = 0; i < lines.length; i++) {
    const h = /^#{1,4}\s/.test(lines[i]);
    if (h) { inDec = /branch|outcome|\btest\b|kill|decid|settled/i.test(lines[i]); if (inDec) decLines++; continue; }
    if (!inDec) continue;
    const mm = re.exec(lines[i]);
    if (mm) return { kind: "NATURE", word: mm[1], line: i + 1 };
  }
  return { kind: "INSTRUMENT", word: null, line: null, why: decLines ? "its deciding sections name no measurement of nature" : "no section headed branch, outcome, test, kill, decided or settled" };
}

const SKIP_DIR = /prefreeze|draft|review|archive|sources|texts/i;
const SKIP_FILE = /DRAFT|as_reviewed|for_review|before_review|_V\d+\.md$|REVIEW/i;

function walk(dir, out = []) {
  if (!fs.existsSync(dir)) return out;
  for (const f of fs.readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, f.name);
    if (f.isDirectory()) { if (!SKIP_DIR.test(f.name) && f.name !== "node_modules" && f.name !== "target") walk(p, out); }
    else if (new RegExp(`(?:${runNames().plan}).*\\.md$`).test(f.name) && !SKIP_FILE.test(f.name)) out.push(p);
  }
  return out;
}

// a section's first paragraph and its list or table lines, by heading word
function section(lines, re) {
  const i = lines.findIndex((l) => /^#{2,3}\s/.test(l) && re.test(l));
  if (i < 0) return null;
  const body = [];
  for (let k = i + 1; k < lines.length && !/^#{1,3}\s/.test(lines[k]); k++) body.push(lines[k]);
  const para = []; for (const l of body) { if (!l.trim()) { if (para.length) break; continue; } if (/^\s*[-|*]|^\s*\d+\./.test(l) && !para.length) break; para.push(l); }
  const items = body.filter((l) => /^\s*(-|\d+\.|\|\s*\**[A-Z]?\w)/.test(l) && !/^\|\s*-+/.test(l) && !/^\|\s*(branch|id|line|name)\s*\|/i.test(l));
  return { heading: lines[i].replace(/^#+\s*/, ""), para: para.join(" "), items, line: i + 1 };
}

// the files in the tree that read a stake: a file beside it whose name starts with its stem and says RESULT or _READ,
// and a file saying RESULT in a folder <stem>_runs/ or <stem>/ beside it
export function readersOf(tree, f) {
  const rel = path.relative(tree, f), dir = path.dirname(f), stem = planStem(path.basename(f));
  if (!fs.existsSync(dir)) return [];
  const sib = fs.readdirSync(dir).filter((x) => stem && x.startsWith(stem) && /RESULT|_READ/i.test(x) && x !== path.basename(f));
  const runDirs = [`${stem.toLowerCase()}_runs`, stem.toLowerCase()].map((d) => path.join(dir, d)).filter((d) => fs.existsSync(d) && fs.statSync(d).isDirectory());
  const inRuns = runDirs.flatMap((d) => fs.readdirSync(d).filter((x) => /RESULT/i.test(x)).map((x) => path.relative(tree, path.join(d, x))));
  return [...sib.map((x) => path.join(path.dirname(rel), x)), ...inRuns];
}
export const isBlindHead = (head) => /\bblind\b|sealed (answers?|records?|envelopes?|values?|numbers?)|\bSEALED\b/i.test(head);
// a stake's freeze from its first 15 lines (the rule above), and the commit that froze it: the one its head names
// (frozen at SHA), else the first commit that put FROZEN in the file, else the first whose message says frozen, else the one
// that added it
export function freezeOf(tree, rel, headLines) {
  const head = headLines.join(" ");
  const fr = /\bFROZEN\b[^0-9\n]{0,24}(\d{4}-\d{2}-\d{2})?/i.exec(head);
  if (!fr) return { frozen: false, draft: "no FROZEN in its head" };
  if (!FREEZE_ACT(headLines) && (NOT_FROZEN.test(head) || NOT_FROZEN_I.test(head))) return { frozen: false, draft: (NOT_FROZEN.exec(head) || NOT_FROZEN_I.exec(head))[0] };
  let commit = (/\bfrozen at\s*`?([0-9a-f]{7,40})\b/i.exec(head) || [])[1] || null, date = fr[1] || null;
  // else the first commit that put FROZEN in it, the first whose message says frozen, the commit that added it
  const tries = [["-S", "FROZEN"], ["-i", "--grep=frozen"], ["--diff-filter=A"]];
  for (const t of tries) {
    if (commit) break;
    let out = null; try { out = execFileSync("git", ["-C", tree, "log", "--reverse", ...t, "--format=%H %as", "--", rel], { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }).trim(); } catch { out = null; }
    const first = out ? out.split("\n")[0].split(" ") : null;
    if (first && first[0]) { commit = first[0]; date = date || first[1]; }
  }
  return { frozen: true, date, commit };
}

export function predictions({ tree, m = null, roots = runNames().roots, natureWords = NATURE_WORDS }) {
  const files = roots.flatMap((r) => walk(path.join(tree, r)));
  const plans = new Set(); if (m && m._g.exps) for (const e of m._g.exps.values()) for (const x of Array.isArray(e.expected) ? e.expected : []) if (e.report && x && x.plan) plans.add(x.plan);
  const cmpRead = new Set(); if (m) for (const r of m._g.rec.values()) if (r.type === "comparison" && (r.match === "met" || r.match === "missed") && r.stake && r.stake.place) cmpRead.add(r.stake.place.path);
  const out = [], drafts = [];
  for (const f of files.sort()) {
    const rel = path.relative(tree, f);
    const text = fs.readFileSync(f, "utf8"), lines = text.split("\n"), head = lines.slice(0, 15).join(" ");
    const fr = /\bFROZEN\b[^0-9\n]{0,24}(\d{4}-\d{2}-\d{2})?/i.exec(head);
    if (!fr) continue;
    if (!FREEZE_ACT(lines) && (NOT_FROZEN.test(head) || NOT_FROZEN_I.test(head))) { const w = (NOT_FROZEN.exec(head) || NOT_FROZEN_I.exec(head))[0]; drafts.push({ file: path.relative(tree, f), says: w }); continue; }
    const readBy = [...readersOf(tree, f), ...(plans.has(rel) ? ["a Study experiment's plan"] : []), ...(cmpRead.has(rel) ? ["a comparison met or missed"] : [])];
    if (readBy.length) continue;
    const blind = isBlindHead(head);
    const title = clean((lines.find((l) => /^#\s/.test(l)) || rel).replace(/^#\s*/, ""));
    const p = { file: rel, frozen: fr[1] || "date not given", title: cut(title, 200), blind };
    if (blind) { p.kind = "UNKNOWN"; p.kindWhy = "blind: its deciding sections are not opened"; }
    else { const k = kindOf(lines, natureWords); p.kind = k.kind; p.kindWord = k.word; p.kindAt = k.line ? `${rel}:${k.line}` : null; p.kindWhy = k.why || null; }
    if (!blind) {
      const pred = section(lines, /predict|expected|the bar\b/i), q = section(lines, /question/i), br = section(lines, /branch|kill|bar/i);
      p.question = q ? cut(q.para, 240) : null;
      p.predicts = pred ? cut(pred.para || pred.items.join(" "), 300) : null;
      p.predictsAt = pred ? `${rel}:${pred.line}` : null;
      p.branches = br ? br.items.slice(0, 4).map((l) => cut(l.replace(/^\s*[-|]\s*|\s*\|\s*$/g, "").replace(/\s*\|\s*/g, ": "), 180)) : [];
      p.branchesAt = br ? `${rel}:${br.line}` : null;
    }
    out.push(p);
  }
  // comparisons in the stores sealed before their read and not read yet
  const pending = [];
  if (m) for (const r of m._g.rec.values()) if (r.type === "comparison" && r.sealed === "before" && !r.match && (!r.state || /not_run|unfinished|planned/.test(r.state))) pending.push({ id: r.id, statement: r.statement && r.statement.record, expected: cut(r.expected || "", 200), stake: r.stake && r.stake.place ? `${r.stake.place.path}${r.stake.place.at ? `, ${r.stake.place.at}` : ""}` : null, state: r.state || r.match || "not read" });
  return { tree, rules: PREDICTION_RULES, list: out, drafts, pending };
}

export function renderPredictions(P) {
  const L = [`PREDICTIONS: ${P.list.length} frozen stakes not yet read, in ${P.tree}`, ...Object.entries(P.rules).map(([k, v]) => `  ${k}: ${v}`), ""];
  const one = (p) => {
    L.push(`${p.file} (frozen ${p.frozen})${p.blind ? " SEALED" : ""}`, `  ${p.title}`);
    if (p.blind) { L.push("  what it predicts is sealed: the stake is blind, and its contents are not opened"); return; }
    L.push(p.kind === "NATURE" ? `  decided by a measurement of nature: "${p.kindWord}" [${p.kindAt}]` : `  decided by the instrument: ${p.kindWhy}`);
    if (p.question) L.push(`  question: ${p.question}`);
    L.push(`  predicts: ${p.predicts || "no section named prediction, expected or bar; read the branches"}${p.predictsAt ? ` [${p.predictsAt}]` : ""}`);
    if (p.branches.length) { L.push(`  a hit or a miss, in its branches [${p.branchesAt}]:`); for (const b of p.branches) L.push(`    ${b}`); }
    else L.push("  a hit or a miss: no branch section found");
  };
  const groups = [["NATURE", "predictions about nature (decided by a measurement)"], ["INSTRUMENT", "stakes on the instrument (kernel, Lean, engine, replay)"], ["UNKNOWN", "blind stakes (kind not read: their deciding sections are sealed)"]];
  for (const [k, words] of groups) {
    const g = P.list.filter((p) => p.kind === k);
    L.push(`${k}: ${g.length} ${words}`, "");
    for (const p of g) one(p);
    L.push("");
  }
  L.push(`NOT FROZEN: ${(P.drafts || []).length} stakes whose head says draft, not frozen or not reviewed, with no act of freezing (not counted above)`);
  for (const d of P.drafts || []) L.push(`  ${d.file}: head says "${d.says}"`);
  L.push("", `COMPARISONS SEALED BEFORE THEIR READ, NOT READ YET (records in the stores): ${(P.pending || []).length}`);
  for (const c of P.pending || []) L.push(`  ${c.id}: expects "${c.expected}"${c.stake ? ` [${c.stake}]` : ""}; ${c.state}`);
  return L;
}
