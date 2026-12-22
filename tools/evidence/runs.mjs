// Runs of frozen stakes, read from the results documents in one or more trees, each tree labelled. A task is RUN when a
// frozen stake tied to it has a results document and that document's gate table shows every gating gate green. RUN is
// not met: the task's own exit (its plan row) is printed beside it, with what the results document itself lists as owed.
// Every step is a rule printed with the view (RUN_RULES); nothing is judged, and no task is special-cased.
import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { execFileSync } from "node:child_process";
import { idsIn } from "./path.mjs";
import { cells } from "./path.mjs";
import { metOf, renderMet } from "./met.mjs";

const uniq = (a) => [...new Set(a)];
const git = (dir, args) => { try { return execFileSync("git", ["-C", dir, ...args], { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }).trim(); } catch { return null; } };
const read = (f) => { try { return fs.statSync(f).isFile() ? fs.readFileSync(f, "utf8") : null; } catch { return null; } };
const clean = (s) => String(s ?? "").replace(/\*\*?|`/g, "").replace(/\s+/g, " ").trim();

// The names a second project sets in config.json "runs": the folders searched, and the words that mark a results
// document and a plan in a file name (regular-expression alternations). The defaults are CIRISHolon's.
const NAMES = { roots: ["conformance", "engine"], results: "RESULTS", plan: "STAKE" };
export function setRunNames(c = {}) { for (const k of ["roots", "results", "plan"]) if (c && c[k]) NAMES[k] = c[k]; }
export const runNames = () => NAMES;
// a plan's stem: its name less the plan word and what follows it (X_STAKE.md -> X); for a name that opens with the
// plan word (PREREG_X.md), what follows the word (X)
export function planStem(base) {
  const tail = base.replace(new RegExp(`_?(?:${NAMES.plan}).*\\.md$`), "");
  return tail || base.replace(new RegExp(`^(?:${NAMES.plan})_?`), "").replace(/\.md$/, "");
}

export const RUN_RULES = {
  results: "a file whose name holds RESULTS and ends .md under conformance/ or engine/, not in a pre-freeze, draft, review or archive folder",
  stake: "the first file named *STAKE*.md in the results document's first 15 lines, found beside it or from the tree's root; frozen when the stake's first 15 lines say FROZEN in capitals or its stake block says 'status: Frozen'",
  task: "the stake block's 'task:' line (the plan's ids); else the ids after 'GANTT task' or 'GANTT tasks' in the stake's first 15 lines",
  frozenAt: "the commit after 'frozen at' in the results document's first 15 lines, else in the stake's",
  gates: "the gate table is the results document's own (a section whose heading says gate or gates, holding a table with a column whose cells start with green, yes, red, no, not run, void or fail); else a file named GATES* that the document names; else the most recently committed GATES* file in a folder the document names (a tie: the shortest name). A gate is a row whose first word starts G and a digit or a hyphen; the last row of a gate stands; a row saying 'gates nothing', 'not a gate' or 'confirming only' does not gate; a gating gate is green when its status reads green or yes",
  run: "RUN: a frozen stake tied to the task, a results document for it, a gate table with at least one gating gate, and every gating gate green",
  proved: "PROVED: a RUN whose results document's lead (the first bold passage of its result section) counts its staked Lean statements as all holding ('all N ... statements ... proved as stated' or 'build as staked' or 'in the file', 'every one of the N staked declarations', 'staked declaration ..., N in all') and no rule answer names REFUTED, ADDED, NOT-DECIDED or NOT-READ",
  answers: "each rule of the stake block (rule.NAME.answers) with the answer words of the stake found in the results document's rule table (each answer column), else in the document's first sentence that names the rule and one of its answer words; when a cell states its answer 'under amendment N' and names a literal reading, a parenthesis or semicolon clause naming the literal reading is history, not the answer, and the answer prints as standing under amendment N",
  independent: "a heading in the results document that says 'after the independent read' (or 'after the second independent read'): Corrections, Finding or Added after it; or an amendment beside the stake (its name starts with the stake's stem and holds AMEND) whose first 15 lines say 'independent read', 'reader' or 'reading', on a line that does not say 'before any read' or 'before the run'",
  owes: "the plan row's deliverable (the task's exit, its own words), the runs the stake asks against the runs the answers are marked with ('k of n'), and the results document's headings that say Owed, Awaiting, Open, What this does not show or What a tighter result needs",
};

const SKIP_DIR = /prefreeze|draft|review|archive|sources|texts|node_modules|^target$/i;
function walk(dir, re, out = []) {
  if (!fs.existsSync(dir)) return out;
  for (const f of fs.readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, f.name);
    if (f.isDirectory()) { if (!SKIP_DIR.test(f.name) && !f.name.startsWith(".")) walk(p, re, out); }
    else if (re.test(f.name)) out.push(p);
  }
  return out;
}

// ------------------------------------------------------------------ the stake

export function stakeFacts(text) {
  const lines = text.split("\n"), head = lines.slice(0, 15).join("\n");
  const block = lines.slice(0, 400);
  const frozen = /\bFROZEN\b/.test(head) || block.some((l) => /^status:\s*Frozen\b/.test(l));
  const taskLine = block.find((l) => /^task:\s*\S/.test(l));
  let tasks = taskLine ? idsIn(taskLine.replace(/^task:/, "")) : [];
  if (!tasks.length) { const m = /GANTT tasks?\s+([^.;(]*)/.exec(head.replace(/\s+/g, " ")); if (m) tasks = idsIn(m[1].split(/\s(?!and\b)[a-z]{3,}/)[0]); }
  const frozenAt = (/frozen at\s*`?([0-9a-f]{7,40})\b/i.exec(head) || [])[1] || null;
  const runs = Number((block.find((l) => /^runs:\s*\d+/.test(l)) || "").replace(/^runs:\s*/, "").split(/\D/)[0]) || null;
  const rules = new Map();
  for (const l of block) {
    const m = /^rule\.([A-Za-z0-9_-]+)\.answers[^:]*:\s*(.*)$/.exec(l);
    if (!m) continue;
    // the answer words: capitalised tokens of the answers line; a lower-case one-letter segment (DSTAR-d) is a number
    const words = uniq([...m[2].matchAll(/\b[A-Z][A-Z0-9]*(?:-[A-Za-z0-9]+)*\b/g)].map((x) => x[0]).filter((w) => w.length >= 2 && /[A-Z]{2}|-/.test(w) && !/^(G\d|K\d$|L\d+$|S$|Q\d|B\d|A\d|E\d)/.test(w) || /^K\d$/.test(w)));
    rules.set(m[1], words);
  }
  return { frozen, tasks, frozenAt, runs, rules };
}
const wordRe = (w) => new RegExp(`(?<![A-Za-z0-9-])${w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&").replace(/-([a-z])(?=-|$)/g, "-\\d+")}(?![A-Za-z0-9-])`);

// ------------------------------------------------------------------ the gate table

const NONGATING = /gates nothing|not a gate|confirming only|does not gate|not gating/i;
// lead: only the cell's first word counts (a table's status column); else a capitalised GREEN or RED anywhere (a text line)
export function statusOf(cell, { lead = false } = {}) {
  const c = clean(cell);
  if (/^(green|yes)\b/i.test(c)) return "green";
  if (/^(red|no|not run|fail|void)\b/i.test(c)) return "not green";
  if (lead) return null;
  if (/\bGREEN\b/.test(c) && !/\bRED\b/.test(c.split("GREEN")[0])) return "green";
  if (/\b(RED|NOT RUN|VOID|FAIL)\b/.test(c)) return "not green";
  return null;
}
const gateId = (cell) => { const w = clean(cell).split(/\s+/)[0] || ""; return /^G(\d|-)[\w-]*$/.test(w) ? w : null; };

// rows of tables (markdown or tab-separated) with a status column, and of text lines "G1 name GREEN ..."
export function gateRows(text, { tablesOnly = false } = {}) {
  const lines = text.split("\n"), rows = [];
  const table = (hdr, body, split) => {
    const H = split(hdr).map((h) => clean(h).toLowerCase());
    const B = body.map(split);
    // the status column: the first whose cells say a status word
    let si = -1;
    for (let k = 1; k < H.length && si < 0; k++) if (B.some((r) => gateId(r[0] || "") && statusOf(r[k] || "", { lead: true }))) si = k;
    if (si < 0) return false;
    for (const r of B) { const id = gateId(r[0] || ""); if (id) rows.push({ id, status: statusOf(r[si] || "", { lead: true }), gating: !NONGATING.test(r.join(" ")), text: clean(r.join(" | ")).slice(0, 160) }); }
    return true;
  };
  let used = false;
  for (let i = 0; i < lines.length; i++) {
    if (/^\s*\|/.test(lines[i]) && /^\s*\|\s*:?-+/.test(lines[i + 1] || "")) {
      let j = i + 2; const body = []; while (j < lines.length && /^\s*\|/.test(lines[j])) body.push(lines[j++]);
      if (table(lines[i], body, cells)) used = true; i = j - 1;
    } else if (lines[i].includes("\t") && i === lines.findIndex((l) => l.includes("\t"))) {
      let j = i + 1; const body = []; while (j < lines.length && lines[j].includes("\t")) body.push(lines[j++]);
      if (table(lines[i], body, (l) => l.split("\t"))) used = true; i = j - 1;
    }
  }
  if (!used && !tablesOnly) for (const l of lines) {
    const m = /^\s*(G(?:\d|-)[\w-]*)\s+(.*)$/.exec(l);
    if (!m) continue;
    const s = /\b(GREEN|RED|NOT RUN|VOID)\b/.exec(m[2]);
    rows.push({ id: m[1], status: s ? statusOf(s[1]) : null, gating: !NONGATING.test(l), text: clean(l).slice(0, 160) });
  }
  return rows;
}
// the last row of each gate stands
export function gateTally(rows) {
  const last = new Map(); for (const r of rows) last.set(r.id, r);
  const gating = [...last.values()].filter((r) => r.gating);
  return { gates: [...last.values()], gating: gating.length, green: gating.filter((r) => r.status === "green").length, notGreen: gating.filter((r) => r.status !== "green").map((r) => r.id) };
}

function sectionBodies(lines, re) {
  const out = [];
  for (let i = 0; i < lines.length; i++) if (/^#{2,4}\s/.test(lines[i]) && re.test(lines[i])) {
    const lvl = /^#+/.exec(lines[i])[0].length; const body = [];
    for (let k = i + 1; k < lines.length && !(new RegExp(`^#{1,${lvl}}\\s`).test(lines[k])); k++) body.push(lines[k]);
    out.push({ heading: lines[i].replace(/^#+\s*/, ""), line: i + 1, body: body.join("\n") });
  }
  return out;
}

// the paths a document names in code spans, resolved beside it, then from the root
// a path written from a run folder: the folders beside the document whose name starts with the document's first word
function namedPaths(text, docDir, tree, doc = "") {
  const out = [];
  const stem = path.basename(doc).split("_")[0].toLowerCase();
  const runDirs0 = stem ? fs.readdirSync(docDir, { withFileTypes: true }).filter((d) => d.isDirectory() && d.name.toLowerCase().startsWith(stem)).map((d) => path.join(docDir, d.name)) : [];
  const runDirs = [...runDirs0, ...runDirs0.flatMap((d) => fs.readdirSync(d, { withFileTypes: true }).filter((x) => x.isDirectory()).map((x) => path.join(d, x.name)))];
  for (const m of text.matchAll(/`([^`\s]+\/[^`\s]*|[^`\s]+\.(?:tsv|txt|log|md))`/g)) {
    const p = m[1].replace(/^kept\./, "");
    for (const c of [path.join(docDir, p), path.join(tree, p), ...runDirs.map((d) => path.join(d, p))]) if (fs.existsSync(c)) { out.push(c); break; }
  }
  return uniq(out);
}

// gate lines a log writes as JSON, one object a line with "gate" and a boolean "green" (and "plant" with "convicted")
export function jsonGateRows(text) {
  const rows = [];
  for (const l of String(text).split("\n")) {
    if (!/^\s*\{.*"gate"/.test(l)) continue;
    let o; try { o = JSON.parse(l); } catch { continue; }
    if (!o || typeof o.gate !== "string" || typeof o.green !== "boolean" || !/^G(\d|-)/.test(o.gate)) continue;
    rows.push({ id: o.gate, status: o.green ? "green" : "not green", gating: !NONGATING.test(l), text: clean(l).slice(0, 160) });
  }
  return rows;
}
export function gatesOf(doc, docText, tree) {
  const base = gatesOf0(doc, docText, tree);
  // logs the document names that write gate lines as JSON: their rows follow the table's, so a later run of a gate stands
  const logs = namedPaths(docText, path.dirname(doc), tree, doc).filter((p) => fs.statSync(p).isFile() && /\.(log|jsonl)$/.test(p));
  const extra = []; const from = [];
  for (const f of logs) { const r = jsonGateRows(read(f) || ""); if (r.length) { extra.push(...r); from.push(path.basename(f)); } }
  if (!extra.length) return base;
  const T = gateTally([...base.gates, ...extra]);
  return { source: `${base.source ? base.source + " + " : ""}JSON gate lines in ${from.length} log${from.length === 1 ? "" : "s"} it names (${from.slice(0, 3).join(", ")}${from.length > 3 ? ", ..." : ""})`, ...T };
}
function gatesOf0(doc, docText, tree) {
  const lines = docText.split("\n"), docDir = path.dirname(doc);
  for (const s of sectionBodies(lines, /\bgates?\b/i)) {
    const rows = gateRows(s.body, { tablesOnly: true });
    if (rows.length) return { source: `${path.relative(tree, doc)}:${s.line} (its section "${clean(s.heading)}")`, ...gateTally(rows) };
  }
  const named = namedPaths(docText, docDir, tree, doc);
  const files = named.filter((p) => /GATES/.test(path.basename(p)) && fs.statSync(p).isFile());
  const pick = (fs_) => {
    const t = (f) => Number(git(path.dirname(f), ["log", "-1", "--format=%ct", "--", path.basename(f)]) || 0);
    return fs_.map((f) => ({ f, t: t(f) })).sort((a, b) => b.t - a.t || path.basename(a.f).length - path.basename(b.f).length)[0].f;
  };
  let file = files.length ? pick(files) : null;
  if (!file) {
    const dirs = uniq(named.map((p) => (fs.statSync(p).isDirectory() ? p : path.dirname(p))).filter((d) => d !== docDir && d.startsWith(docDir)));
    const cands = dirs.flatMap((d) => fs.readdirSync(d).filter((x) => /GATES/.test(x)).map((x) => path.join(d, x))).filter((f) => fs.statSync(f).isFile());
    if (cands.length) file = pick(uniq(cands));
  }
  if (!file) return { source: null, gates: [], gating: 0, green: 0, notGreen: [] };
  return { source: path.relative(tree, file), ...gateTally(gateRows(read(file) || "")) };
}

// ------------------------------------------------------------------ the rule answers

// the operative answer of a cell: a parenthesis or a clause (between semicolons) that names a literal reading is the
// record's history, not the answer, when the cell states its answer under an amendment; the amendment is kept
export function operative(cell) {
  const c = String(cell);
  const am = /\bunder amendment (\d+)\b/i.exec(c);
  if (!am || !/\bliteral\b/i.test(c)) return { text: c, amendment: am ? Number(am[1]) : null, literalDropped: false };
  let t = c;
  for (let k = 0; k < 4; k++) t = t.replace(/\(([^()]*)\)/g, (m, inner) => (/\bliteral\b/i.test(inner) ? "" : m.replace(/[()]/g, (x) => (x === "(" ? "\u0001" : "\u0002"))));
  t = t.replace(/\u0001/g, "(").replace(/\u0002/g, ")");
  t = t.split(";").filter((x) => !/\bliteral\b/i.test(x)).join(";");
  return { text: t, amendment: Number(am[1]), literalDropped: true };
}

export function answersOf(docText, rules) {
  const lines = docText.split("\n"), out = [];
  // rule tables: the first header cell is "rule"
  const rows = new Map();
  for (let i = 0; i < lines.length; i++) {
    if (!/^\s*\|/.test(lines[i]) || !/^\s*\|\s*:?-+/.test(lines[i + 1] || "")) continue;
    const H = cells(lines[i]).map((h) => clean(h).toLowerCase());
    if (H[0] !== "rule") continue;
    const cols = H.map((h, k) => ({ h, k })).filter(({ h, k }) => k > 0 && !/expected|forecast|reads|evidence|instances|log|why/.test(h));
    for (let j = i + 2; j < lines.length && /^\s*\|/.test(lines[j]); j++) {
      const c = cells(lines[j]); const name = clean(c[0]).split(/[\s,(]/)[0];
      if (!rows.has(name)) rows.set(name, []);
      rows.get(name).push(cols.map(({ h, k }) => ({ h, cell: c[k] || "" })));
    }
  }
  const prose = docText.replace(/\s+/g, " ");
  for (const [rule, words] of rules) {
    // every answer word in a piece of text, as written there (a template DSTAR-d gives DSTAR-15), in order
    const found = (cell) => { const hits = []; for (const w of words) { const re = new RegExp(wordRe(w).source, "g"); for (const m of cell.matchAll(re)) hits.push({ t: m[0], i: m.index, n: m[0].length }); }
      hits.sort((a, b) => a.i - b.i || b.n - a.n); const out = []; let end = -1; for (const h of hits) if (h.i >= end) { out.push(h.t); end = h.i + h.n; } return uniq(out).filter((x) => x !== rule); };
    const R = rows.get(rule);
    if (R) {
      const per = new Map(); let amendedBy = null;
      for (const row of R) {
        let prev = null; const byCol = [];
        for (const { h, cell } of row) { const op = operative(cell); if (op.literalDropped) amendedBy = op.amendment; const f = /^\s*the same\b/i.test(clean(cell)) ? prev : found(op.text).join(" / ") || null; if (f) byCol.push({ h, f }); prev = f; }
        const k = uniq(byCol.map((x) => x.f)).length === 1 ? byCol[0].f : byCol.map((x) => `${x.h} ${x.f}`).join(", ");
        if (k) per.set(k, (per.get(k) || 0) + 1);
      }
      if (per.size) { out.push({ rule, answer: [...per].map(([k, n]) => (n > 1 ? `${k} (${n} rows)` : k)).join("; ") + (amendedBy ? `, standing under amendment ${amendedBy} (the literal reading kept as history)` : ""), from: "rule table", amendment: amendedBy }); continue; }
    }
    // a sentence naming the rule and an answer word
    const re = new RegExp(`(?<![A-Za-z0-9-])${rule.replace(/[-]/g, "\\-")}(?![A-Za-z0-9-])[^.]*`, "g");
    let hit = null;
    for (const m of prose.matchAll(re)) { const f = found(m[0].slice(rule.length)); if (f.length) { hit = f; break; } }
    out.push(hit ? { rule, answer: hit.join(", "), from: "sentence" } : { rule, answer: null, from: null });
  }
  return out;
}

// the count of staked Lean statements the result's lead says hold, as written there
export function leanCount(docText) {
  const lines = docText.split("\n");
  const i = lines.findIndex((l) => /^#{2,3}\s+The result\b/i.test(l));
  const rest = (i >= 0 ? lines.slice(i + 1) : lines).join("\n");
  const b = /\*\*([\s\S]+?)\*\*/.exec(rest);
  if (!b) return null;
  const t = b[1].replace(/\s+/g, " ");
  let m = /\ball (\d+) ((?:owed |staked )?(?:Lean )?(?:statements|declarations))\b[^.;]*?(?:proved as stated|build as staked|in the file)/i.exec(t);
  if (m) return { n: Number(m[1]), noun: m[2], text: cut0(m[0]) };
  m = /\bevery one of the (\d+) (staked (?:Lean )?(?:statements|declarations))\b/i.exec(t);
  if (m) return { n: Number(m[1]), noun: m[2], text: cut0(m[0]) };
  m = /\b(staked declarations?)\b[^.]*?, (\d+) in all\b/i.exec(t);
  if (m) return { n: Number(m[2]), noun: "staked declarations", text: cut0(m[0]) };
  return null;
}
const cut0 = (s) => (s.length > 160 ? s.slice(0, 157) + "..." : s);

// a run's standing in words, for the path and every view that prints a standing
export function runWords(r) {
  return `${r.proved ? `proved, ${r.lean.n} of ${r.lean.n} ${r.lean.noun}` : "run"} (frozen stake ${path.basename(r.stake)} at ${r.frozenAt ? r.frozenAt.slice(0, 8) : "?"}, gates ${r.gates.green} of ${r.gates.gating} green; ${r.trees.join(", ")})`;
}

// ------------------------------------------------------------------ one tree, then several

export function runsInTree(tree, label = null, { roots = NAMES.roots } = {}) {
  const docs = roots.flatMap((r) => walk(path.join(tree, r), new RegExp(`(?:${NAMES.results}).*\\.md$`)));
  const out = [];
  for (const doc of docs.sort()) {
    const text = read(doc); if (!text) continue;
    const lines = text.split("\n"), head = lines.slice(0, 15).join("\n");
    const sm = new RegExp("`?((?:[\\w.-]+/)*[\\w.-]*(?:" + NAMES.plan + ")[\\w.-]*\\.md)`?").exec(head);
    if (!sm) continue;
    const stakePath = [path.join(path.dirname(doc), sm[1]), path.join(path.dirname(doc), path.basename(sm[1])), path.join(tree, sm[1])].find((p) => read(p));
    if (!stakePath) continue;
    const st = stakeFacts(read(stakePath));
    if (!st.tasks.length) continue;
    const frozenAt = (/frozen at\s*`?([0-9a-f]{7,40})\b/i.exec(head) || [])[1] || st.frozenAt;
    const gates = gatesOf(doc, text, tree);
    const answers = answersOf(text, st.rules);
    const ind = lines.map((l, i) => ({ l, i })).filter(({ l }) => /^#{2,4}\s+.*\bafter the (?:\w+ )?independent read/i.test(l)).map(({ l, i }) => ({ heading: l.replace(/^#+\s*/, ""), line: i + 1 }));
    // an amendment beside the stake (its name starts with the stake's stem and holds AMEND) whose first 15 lines say it
    // follows an independent read, reader or reading
    { const sdir = path.dirname(stakePath), stem = planStem(path.basename(stakePath));
      for (const f of fs.readdirSync(sdir).filter((x) => stem && x.startsWith(stem) && /AMEND.*\.md$/.test(x)).sort()) {
        const hl = (read(path.join(sdir, f)) || "").split("\n").slice(0, 15);
        const k = hl.findIndex((l) => /\bindependent read(?:er|ing)?\b/i.test(l) && !/\bbefore (?:any|the) (?:read|run)\b/i.test(l));
        if (k >= 0) ind.push({ heading: `${f}:${k + 1}: ${clean(hl[k]).replace(/^#+\s*/, "").slice(0, 140)}`, line: k + 1, file: path.relative(tree, path.join(sdir, f)) });
      } }
    const marked = uniq([...text.matchAll(/\((\d) of (\d)\)/g)].filter((m) => st.runs && Number(m[2]) === st.runs).map((m) => `${m[1]} of ${m[2]}`));
    const owes = lines.map((l, i) => ({ l, i })).filter(({ l }) => /^#{2,3}\s+(Owed|Awaiting|Open questions|What this does not show|What a tighter result needs)/i.test(l)).map(({ l, i }) => `${clean(l.replace(/^#+\s*/, ""))} (:${i + 1})`);
    const run = st.frozen && gates.gating > 0 && gates.green === gates.gating;
    const lean = leanCount(text);
    const bad = answers.filter((a) => a.answer && /\b(REFUTED|NOT-DECIDED|NOT-READ)\b|-ADDED\b|\bADDED\b/.test(a.answer)).map((a) => a.rule);
    const proved = run && !!lean && !bad.length;
    out.push({ tree: label || tree, treeDir: tree, tasks: st.tasks, results: path.relative(tree, doc), digest: crypto.createHash("sha256").update(text).digest("hex").slice(0, 12),
      title: clean((lines.find((l) => /^#\s/.test(l)) || "").replace(/^#\s*/, "")), stake: path.relative(tree, stakePath), frozen: st.frozen, frozenAt,
      gates, answers, independent: ind, runsStaked: st.runs, runsMarked: marked, owes, run, proved, lean, notProvedBy: bad });
  }
  return out;
}

// trees: [{ label, dir }]. The same results document (same path, same bytes) in several trees is one entry with every label.
export function readRuns(trees, { met = null, rowOf = null } = {}) {
  const all = new Map();
  for (const t of trees) for (const r of runsInTree(t.dir, t.label)) {
    const k = `${r.results}\t${r.digest}`;
    if (all.has(k)) all.get(k).trees.push(t.label); else all.set(k, { ...r, trees: [t.label] });
  }
  const byTask = new Map();
  for (const r of all.values()) for (const id of r.tasks) { if (!byTask.has(id)) byTask.set(id, []); byTask.get(id).push(r); }
  for (const list of byTask.values()) list.sort((a, b) => Number(b.run) - Number(a.run) || a.results.localeCompare(b.results));
  const isRun = (id) => (byTask.get(id) || []).some((r) => r.run);
  const best = (id) => (byTask.get(id) || []).filter((r) => r.run).sort((a, b) => Number(b.proved) - Number(a.proved))[0] || null;
  // MET (met.mjs): RUN, the independent read, every clause of the plan row tied and checked
  const metBy = new Map();
  for (const id of byTask.keys()) if (best(id)) metBy.set(id, metOf(id, { M: met, run: best(id), row: rowOf ? rowOf(id) : null, trees }));
  const isMet = (id) => !!(metBy.get(id) && metBy.get(id).met);
  const owedWords = (id) => { const x = metBy.get(id); if (!x || !x.tied || x.met) return ""; return `; MET not: ${x.why}${x.owed.length ? `, owed ${x.owed.map((c) => `"${c.clause}"`).join(", ")}` : ""}`; };
  const words = (id) => { const r = best(id); return r ? `${isMet(id) ? "met, " : ""}${runWords(r)}${owedWords(id)}` : null; };
  return { trees, entries: [...all.values()], byTask, isRun, isMet, met: (id) => metBy.get(id) || null, best, words, rules: RUN_RULES };
}

// a task's runs in lines; exit: the plan row's words
export function renderTaskRuns(id, R, { exit = null, indent = "    " } = {}) {
  const L = [];
  for (const r of R.byTask.get(id) || []) {
    const g = r.gates;
    L.push(`${indent}${id} ${r.proved ? `PROVED (${r.lean.n} of ${r.lean.n} ${r.lean.noun}), RUN` : r.run ? "RUN" : "NOT RUN"} [${r.trees.join(", ")}]: stake ${r.stake}${r.frozen ? "" : " (not frozen)"}, frozen at ${r.frozenAt ? r.frozenAt.slice(0, 8) : "no commit named"}; results ${r.results}`);
    if (r.run && !r.proved) L.push(`${indent}  not PROVED by the rule: ${r.lean ? `rule answers ${r.notProvedBy.join(", ")} name REFUTED, ADDED, NOT-DECIDED or NOT-READ` : "the result's lead gives no count of staked Lean statements holding"}`);
    L.push(`${indent}  gates: ${g.source ? `${g.green} of ${g.gating} gating gates green${g.notGreen.length ? ` (not green: ${g.notGreen.join(", ")})` : ""}, from ${g.source}` : "no gate table found"}`);
    L.push(`${indent}  rules (the stake's answer words): ${r.answers.length ? r.answers.map((a) => `${a.rule} ${a.answer || "(no answer word found)"}`).join("; ") : "the stake block names no rule"}`);
    L.push(`${indent}  independent read: ${r.independent.length ? r.independent.map((x) => (x.file ? `"${x.heading}"` : `"${x.heading}" (:${x.line})`)).join(", ") : "no heading 'after the independent read' in the results"}`);
    const parts = [];
    if (exit) parts.push(`the plan row (${exit.at}): "${exit.text}"`);
    if (r.runsStaked) parts.push(`the stake asks ${r.runsStaked} runs; answers marked ${r.runsMarked.length ? r.runsMarked.join(", ") : "with no 'k of n'"}`);
    if (r.owes.length) parts.push(`the results document's headings: ${r.owes.join("; ")}`);
    L.push(`${indent}  exit still owes: ${parts.length ? parts.join(" | ") : "nothing named"}`);
    if (r.run && R.best(id) === r && R.met) L.push(...renderMet(R.met(id), { indent: indent + "  " }));
  }
  return L;
}
