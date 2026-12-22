// --appendix PAPER.md: the blueprint appendices of a paper whose numbered results carry markers. The body of the
// paper states each result in ordinary notation; the formal check, the computations, the preregistrations and the
// dependencies are read here from the trees and printed as markdown, so the body names no file and no declaration.
//
// A numbered result is a bold heading, then a status mark, then (anywhere before the next result) one marker:
//
//   **Theorem 2.3 (Top speed).** ✓ For every spin rule ...
//   <!-- {#thm:2.3} lean: StraightLine.step1_one_cell_per_frame, OffsetWalk.speed_bound; uses: def:1.4 -->
//
// Kinds: Definition, Theorem, Proposition, Lemma, Corollary, Remark, Computation (numbered C.n), Ruling,
// Identification, Prediction, Conjecture. Marks: ✓ proved and checked, ◇ computed, ○ open with its test, △ proved on paper and not yet formal,
// ⚑ ruled by the research lead. Marker fields, separated by ";":
//   lean:  Lean declarations, Module.name (Module is the file lean/CIRISHolon/Module.lean), comma separated
//   run:   a results file or a stake whose results the view finds (path from the tree's root)
//   stake: a frozen stake the result cites (a preregistration)
//   uses:  labels of results this one uses, beside those the view finds itself
//   test:  for an open result, the run or task that decides it (words)
//   source: a record the result is read from that is neither a run nor a stake (a note, a ruling, a table); listed in C
//   convergent: formal results of another repository that reach the same statement, Repo:Module.name; listed in F, not
//          checked here (the view reads only this tree)
// Nothing after a heading "## Appendix" is read as a result. Nothing here opens a sealed stake past its head.
import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { execFileSync } from "node:child_process";
import { freezeOf, readersOf, isBlindHead } from "./predictions.mjs";

export const APPENDIX_RULES = {
  status: "a Lean declaration is proved when a declaration of that name (theorem, lemma, def, abbrev, structure, inductive, instance, class) stands in lean/CIRISHolon/Module.lean, or in the one file that declares it under that namespace, with no sorry in its code (comments stripped) up to the next declaration; else owed. Its module is in the build when the root import list lean/CIRISHolon.lean imports it",
  axioms: "pinned by name when lean/Audit/AxiomAudit.lean holds assert_standard_axioms for it (the standard three: propext, Classical.choice, Quot.sound); printed when a table of config appendix.axiom_tables lists it; swept when its file is in a namespace the audit's assert_namespace_clean covers (at most the standard three); else not pinned",
  computation: "a run: field names a results file, or a stake whose results the view finds (a *RESULT* file beside it whose head names it); the stake is the *STAKE*.md the results' head names; the instrument and its digest are read from the results' head line that says Instrument; the reproduction command is the first code block under a heading saying reproduce or replay, else the first code block whose first line runs node, bash, cargo, lake or a script, else a line \"command_runs:\" (or \"command:\"), else the first inline code span that runs node, bash, sh, cargo, lake or python, else the driver or host script the results' head names (node or bash on that file), else the engine example its head names (cargo run --release -p CRATE --example NAME, from engine/)",
  freeze: "the freeze commit is the one the results' or the stake's head names (frozen at SHA, frozen SHA); else the first commit that put FROZEN in the stake, else the first whose message says frozen, else the one that added it; the date is the one beside FROZEN in its head, else that commit's date",
  read: "read when a results or read file beside the stake starts with its stem (predictions.mjs, readers), unread otherwise; a sealed stake (its head says blind or sealed) is listed by its title only and never opened past its first 15 lines",
  dependencies: "a result uses another when its marker says so (uses:), when the code of one of its Lean declarations names a declaration of the other (bare in the same file, Module.name or under an open elsewhere), when its stake's witness: line names one, or when a record of the evidence graph that grounds on it rests on a record that grounds on the other",
};

const KINDS = "Definition|Theorem|Proposition|Lemma|Corollary|Remark|Computation|Ruling|Identification|Prediction|Conjecture";
const HEAD = new RegExp(`\\*\\*(${KINDS})\\s+((?:[A-Z]\\.)?\\d+(?:\\.\\d+)*)\\s*(?:\\(([^)]*)\\))?\\.?\\*\\*\\.?\\s*([✓◇○△⚑])?`);
const MARK = /<!--\s*\{#([A-Za-z]+):([\w.]+)\}\s*([\s\S]*?)-->/;
const MARKWORD = { "✓": "proved and checked", "◇": "computed", "○": "open", "△": "proved on paper", "⚑": "ruled" };
const uniq = (a) => [...new Set(a)];
const sha = (b) => crypto.createHash("sha256").update(b).digest("hex");
const git = (dir, args) => { try { return execFileSync("git", ["-C", dir, ...args], { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }).trim(); } catch { return null; } };
const read = (p) => { try { return fs.readFileSync(p, "utf8"); } catch { return null; } };
const stripComments = (t) => t.replace(/\/-[\s\S]*?-\//g, (m) => m.replace(/[^\n]/g, " ")).replace(/--[^\n]*/g, "");
const DECL = /^\s*(?:@\[[^\]]*\]\s*)?(?:private\s+|protected\s+)?(?:noncomputable\s+)?(?:theorem|lemma|def|abbrev|structure|inductive|instance|class)\s+([A-Za-z_][\w.'!?]*)/;
const cell = (s) => String(s ?? "").replace(/\|/g, "\\|").replace(/\s+/g, " ").trim();
// a registration's question as printed in P: its title without the freeze notice (the date and commit have their own
// columns) and without a leading work-item code ("A9a: ", "F3a (G6): ")
export const questionOf = (t) => String(t || "").replace(/\s*\(FROZEN\b[^)]*\)/g, "").replace(/\.?\s*(?:STAKE\.\s*)?FROZEN\b.*$/, "").replace(/^[A-Z]\d+[a-z]?(?:\s*\([A-Z]\d+\))?:\s*/, "").trim();

// ------------------------------------------------------------------ the paper

// A LaTeX paper: a numbered result is an environment whose optional argument is its number and name, then a mark macro,
// and its marker is a comment line in the same form directly under the opening line:
//   \begin{theorem}[2.13 (Thirty-six wells)] \mkproved
//   % {#thm:2.13} lean: ConeCount.count_36; uses: def:1.1
// Nothing after \appendix is read as a result.
export const isTexPaper = (text) => /\\documentclass\b|\\begin\{document\}/.test(text);
const TEXKIND = Object.fromEntries(KINDS.split("|").map((k) => [k.toLowerCase(), k]));
const HEAD_TEX = new RegExp(`\\\\begin\\{(${Object.keys(TEXKIND).join("|")})\\}\\[\\s*((?:[A-Z]\\.)?\\d+(?:\\.\\d+)*)\\s*(?:\\((.*)\\))?\\s*\\]\\s*(?:\\\\(mk\\w+))?`);
const MARK_TEX = /^\s*%\s*\{#([A-Za-z]+):([\w.]+)\}\s*(.*)$/;
const TEXMARK = { mkproved: "✓", mkcomputed: "◇", mkopen: "○", mkpaper: "△", mkruled: "⚑" };
function headOf(l, tex) {
  if (!tex) { const h = HEAD.exec(l); return h && { kind: h[1], number: h[2], name: (h[3] || "").trim(), mark: h[4] || null }; }
  const h = HEAD_TEX.exec(l); return h && { kind: TEXKIND[h[1]], number: h[2], name: (h[3] || "").trim(), mark: TEXMARK[h[4]] || null };
}

export function parsePaper(text) {
  const tex = isTexPaper(text);
  const lines = text.split("\n");
  const stop = lines.findIndex((l) => (tex ? /^\s*\\appendix\b/.test(l) : /^##\s+Appendix\b/i.test(l)));
  const body = stop < 0 ? lines : lines.slice(0, stop);
  const results = [], notes = [];
  let cur = null;
  body.forEach((l, i) => {
    const h = headOf(l, tex);
    if (h) { cur = { ...h, line: i + 1, label: null, lean: [], run: [], stake: [], uses: [], source: [], convergent: [], test: null }; results.push(cur); }
    const mm = tex ? MARK_TEX.exec(l) : MARK.exec(l);
    if (!mm) return;
    if (!cur) { notes.push(`line ${i + 1}: marker {#${mm[1]}:${mm[2]}} before any numbered result`); return; }
    if (cur.label) { notes.push(`line ${i + 1}: a second marker for ${cur.kind} ${cur.number}`); return; }
    if (mm[2] !== cur.number) notes.push(`line ${i + 1}: marker {#${mm[1]}:${mm[2]}} under ${cur.kind} ${cur.number}`);
    cur.label = `${mm[1]}:${mm[2]}`;
    for (const part of mm[3].split(";")) {
      const k = /^\s*(lean|run|stake|uses|test|source|convergent)\s*:\s*([\s\S]*)$/.exec(part);
      if (!k) { if (part.trim()) notes.push(`line ${i + 1}: field not read: ${part.trim()}`); continue; }
      const v = k[2].trim();
      if (k[1] === "test") cur.test = v;
      else cur[k[1]].push(...v.split(/[,\s]+/).map((x) => x.replace(/`/g, "")).filter(Boolean));
    }
  });
  for (const r of results) if (!r.label) notes.push(`line ${r.line}: ${r.kind} ${r.number} has no marker`);
  return { results, notes, bodyLines: body.length, tex };
}

// ------------------------------------------------------------------ the Lean trees

export function leanDecls(tree, cfg) {
  const dir = path.join(tree, cfg.lean_dir || "lean/CIRISHolon");
  const files = new Map(); // module -> { rel, code, decls: Map(name -> { line, body }), ns, opens }
  const byName = new Map(); // last name -> [module]
  if (!fs.existsSync(dir)) return { files, byName };
  const walk = (d) => { for (const f of fs.readdirSync(d, { withFileTypes: true })) { const p = path.join(d, f.name); if (f.isDirectory()) walk(p); else if (f.name.endsWith(".lean")) one(p); } };
  const one = (p) => {
    const mod = path.relative(dir, p).replace(/\.lean$/, "").split(path.sep).join(".");
    const code = stripComments(fs.readFileSync(p, "utf8"));
    const lines = code.split("\n"), decls = new Map(), starts = [];
    lines.forEach((l, i) => { const m = DECL.exec(l); if (m) starts.push({ name: m[1], i }); else if (/^\s*(end|namespace|section)\b/.test(l)) starts.push({ name: null, i }); });
    starts.forEach((s, k) => { if (!s.name) return; const end = k + 1 < starts.length ? starts[k + 1].i : lines.length; const last = s.name.split(".").pop(); if (!decls.has(last)) decls.set(last, { line: s.i + 1, body: lines.slice(s.i, end).join("\n"), full: s.name }); });
    const ns = uniq([...code.matchAll(/^namespace\s+(\S+)/gm)].map((m) => m[1]));
    const opens = uniq([...code.matchAll(/^\s*open\s+([^\n]+)/gm)].flatMap((m) => m[1].split(/\s+/)).filter((x) => /^[A-Z]/.test(x)).map((x) => x.replace(/^CIRISHolon\./, "")));
    files.set(mod, { rel: path.relative(tree, p), code, decls, ns, opens });
    for (const n of decls.keys()) { if (!byName.has(n)) byName.set(n, []); byName.get(n).push(mod); }
  };
  walk(dir);
  return { files, byName };
}

// Module.name -> where it is declared; a name whose first part is no file resolves to the one file declaring it in that namespace
export function resolveDecl(L, name) {
  const parts = name.split("."), last = parts.pop(), mod = parts.join(".");
  const f = L.files.get(mod);
  if (f && f.decls.has(last)) return { module: mod, file: f, decl: f.decls.get(last) };
  const cands = (L.byName.get(last) || []).filter((m) => { const g = L.files.get(m); return g.ns.some((n) => n.endsWith(mod) || n.endsWith(`.${mod}`)) || g.decls.get(last).full.startsWith(`${mod}.`); });
  if (cands.length === 1) { const g = L.files.get(cands[0]); return { module: cands[0], file: g, decl: g.decls.get(last) }; }
  return { module: f ? mod : null, file: f || null, decl: null, why: cands.length > 1 ? `declared in ${cands.length} files` : f ? `no declaration ${last} in ${f.rel}` : `no file for ${mod}` };
}

export function readAudit(tree, cfg) {
  const text = read(path.join(tree, cfg.audit_file || "lean/Audit/AxiomAudit.lean")) || "";
  const pinned = new Set([...text.matchAll(/^assert_standard_axioms\s+(\S+)/gm)].map((m) => m[1].replace(/^CIRISHolon\./, "")));
  const noSorry = new Set([...text.matchAll(/^assert_no_sorry\s+(\S+)/gm)].map((m) => m[1].replace(/^CIRISHolon\./, "")));
  const swept = [...text.matchAll(/^assert_namespace_clean\s+(\S+)/gm)].map((m) => m[1]);
  const printed = new Map();
  for (const t of cfg.axiom_tables || ["conformance/m1/LEAN_NAMES.tsv"]) {
    const rows = (read(path.join(tree, t)) || "").split("\n").filter(Boolean).map((l) => l.split("\t"));
    const h = rows.shift() || []; const ni = h.indexOf("name"), ai = h.indexOf("axioms");
    if (ni < 0 || ai < 0) continue;
    for (const r of rows) if (r[ni]) printed.set(r[ni].replace(/^CIRISHolon\./, ""), { axioms: r[ai], table: t });
  }
  return { file: cfg.audit_file || "lean/Audit/AxiomAudit.lean", present: !!text, pinned, noSorry, swept, printed };
}

function axiomsOf(A, module, fullName, file) {
  const keys = uniq([`${module}.${fullName.split(".").pop()}`, fullName, `${module}.${fullName}`]);
  for (const k of keys) if (A.pinned.has(k)) return "propext, Classical.choice, Quot.sound (pinned by name in the audit)";
  for (const k of keys) if (A.printed.has(k)) return `${A.printed.get(k).axioms} (printed, ${path.basename(A.printed.get(k).table)})`;
  if (file && A.swept.some((s) => file.ns.some((n) => n === s || n.startsWith(`${s}.`)))) return "at most the standard three (the audit's namespace sweep)";
  return "not pinned";
}

// ------------------------------------------------------------------ stakes and runs

const resultsHead = (text) => text.split("\n").slice(0, 15).join("\n");
function stakeOfResults(tree, rel, text) {
  const sm = /`?((?:[\w.-]+\/)*[\w.-]*STAKE[\w.-]*\.md)`?/.exec(resultsHead(text));
  if (!sm) return null;
  const dir = path.dirname(path.join(tree, rel));
  const p = [path.join(dir, sm[1]), path.join(dir, path.basename(sm[1])), path.join(tree, sm[1])].find((x) => fs.existsSync(x));
  return p ? path.relative(tree, p) : null;
}
function resultsOfStake(tree, rel) {
  const dir = path.dirname(path.join(tree, rel)), base = path.basename(rel), stem = base.replace(/_?STAKE.*\.md$/, "");
  if (!fs.existsSync(dir)) return [];
  return fs.readdirSync(dir).filter((x) => stem && x.startsWith(stem) && /RESULT/i.test(x) && x.endsWith(".md")).filter((x) => resultsHead(read(path.join(dir, x)) || "").includes(base)).sort().map((x) => path.relative(tree, path.join(dir, x)));
}
export function instrumentOf(text) {
  const head = resultsHead(text).replace(/\n/g, " ");
  const i = head.search(/\bInstruments?\b\s*[:,]/);
  if (i < 0) return null;
  const s = head.slice(i, i + 600).split(/\.\s+(?=[A-Z])/)[0];
  const file = (/`([^`\s]+\.[A-Za-z0-9]+)`/.exec(s) || [])[1] || null;
  const dig = (/sha-?256\s*`?([0-9a-f]{8,64})/i.exec(s) || /`([0-9a-f]{8,64})(?:\.\.\.)?`/.exec(s) || [])[1] || null;
  return { file, digest: dig, words: s.trim() };
}
export function reproductionOf(text) {
  const lines = text.split("\n");
  const block = (from) => { let a = -1; for (let k = from; k < lines.length; k++) { if (/^```/.test(lines[k])) { if (a < 0) a = k; else return lines.slice(a + 1, k).join("\n").trim(); } else if (a < 0 && k > from && /^#{1,3}\s/.test(lines[k])) return null; } return null; };
  const h = lines.findIndex((l) => /^#{2,4}\s.*\b(reproduc|replay)/i.test(l));
  if (h >= 0) { const b = block(h + 1); if (b) return b; }
  for (let k = 0; k < lines.length; k++) if (/^```/.test(lines[k]) && /^\s*(node|bash|sh|cargo|lake|\.\/|python3?)\b/.test(lines[k + 1] || "")) { const b = block(k); if (b) return b; }
  // no code block: a line naming the commands run, then an inline span that runs a command, then the head's driver or host
  const cr = lines.map((l) => /^\s*(?:command_runs|commands?)\s*:\s*(.+)$/i.exec(l)).find(Boolean);
  if (cr) return cr[1].trim();
  for (const l of lines) { const m = /`((?:node|bash|sh|cargo|lake|python3?)\s[^`]+)`/.exec(l); if (m) return m[1].trim(); }
  const hd = resultsHead(text).replace(/\n/g, " ");
  const dv = /\b(?:[Dd]river|[Hh]ost|by)\b[^`]{0,40}`([^`\s]+\.(?:mjs|js|sh))`/.exec(hd);
  if (dv) return /\.sh$/.test(dv[1]) ? `bash ${dv[1]}` : `node ${dv[1]}`;
  const ex = /`engine\/crates\/([\w-]+)\/examples\/([\w-]+)\.rs`/.exec(hd);
  if (ex) return `(from engine/) cargo run --release -p ${ex[1]} --example ${ex[2]}`;
  return null;
}
function witnessNames(text) { return uniq(text.split("\n").filter((l) => /^witness:/.test(l)).flatMap((l) => [...l.matchAll(/`([A-Za-z_][\w.'!?]*\.[\w'!?]+)`/g)].map((m) => m[1].replace(/^CIRISHolon\./, "")))); }

function stakeEntry(tree, rel) {
  // the head first, from the file's first bytes; the rest is read only when the head says it is not sealed
  const abs = path.join(tree, rel);
  if (!fs.existsSync(abs)) return { stake: rel, missing: true };
  const fd = fs.openSync(abs, "r"), buf = Buffer.alloc(8192), got = fs.readSync(fd, buf, 0, buf.length, 0); fs.closeSync(fd);
  const head = buf.subarray(0, got).toString("utf8").split("\n").slice(0, 15);
  const blind = isBlindHead(head.join(" "));
  const text = blind ? null : read(abs);
  const title = (head.find((l) => /^#\s/.test(l)) || rel).replace(/^#\s*/, "").replace(/`/g, "").trim();
  const fr = freezeOf(tree, rel, head);
  const readers = blind ? [] : readersOf(tree, path.join(tree, rel));
  // a results file that names the freeze commit in its head (frozen SHA) is the record of what was run
  for (const x of readers) { const c = (/\bfrozen(?: at)?\s*`?([0-9a-f]{7,40})\b/i.exec(resultsHead(read(path.join(tree, x)) || "")) || [])[1]; if (c && fr.frozen) { fr.commit = c; break; } }
  return { stake: rel, title, blind, frozen: fr.frozen, date: fr.date, commit: fr.commit, draft: fr.draft, read: readers.length > 0, readers, witness: blind ? [] : witnessNames(text) };
}

// ------------------------------------------------------------------ the view

export function buildAppendix({ tree, paper, cfg = {}, ix = null }) {
  const text = read(paper);
  if (text == null) return { missing: `no paper at ${paper}` };
  const P = parsePaper(text);
  const L = leanDecls(tree, cfg), A = readAudit(tree, cfg);
  const rootText = read(path.join(tree, cfg.lean_root || "lean/CIRISHolon.lean")) || "";
  const inRoot = (mod) => new RegExp(`^import CIRISHolon\\.${mod.replace(/\./g, "\\.")}\\s*$`, "m").test(rootText);
  const commit = git(tree, ["rev-parse", "HEAD"]), dirty = !!git(tree, ["status", "--porcelain", "--untracked-files=no"]);
  const F = [], C = [], stakes = new Map(), notes = [...P.notes];
  const addStake = (rel) => { if (!stakes.has(rel)) stakes.set(rel, stakeEntry(tree, rel)); return stakes.get(rel); };
  for (const r of P.results) {
    r.ref = `${r.kind} ${r.number}`;
    r.decls = r.lean.map((n) => {
      const d = resolveDecl(L, n);
      if (!d.decl) return { name: n, module: d.module, status: "owed", why: d.why, axioms: "none: not declared" };
      const sorry = /\bsorry\b/.test(d.decl.body);
      return { name: n, module: d.module, file: d.file.rel, line: d.decl.line, status: sorry ? "owed" : "proved", why: sorry ? "holds sorry" : null, inRoot: inRoot(d.module), axioms: sorry ? "sorryAx" : axiomsOf(A, d.module, d.decl.full, d.file), _d: d };
    });
    if (r.decls.length) {
      const status = r.decls.every((d) => d.status === "proved") ? (r.decls.every((d) => d.inRoot) ? "proved, no sorry" : "proved, no sorry; a module outside the root import list") : "owed";
      F.push({ result: r, status });
      if (r.mark === "✓" && status === "owed") notes.push(`${r.ref} is marked ✓ and the tree says owed`);
    } else if (r.mark === "✓" && !r.run.length) notes.push(`${r.ref} is marked ✓ and names no Lean declaration`);
    if (r.mark === "△" && r.decls.length && r.decls.every((d) => d.status === "proved")) notes.push(`${r.ref} is marked △ (proved on paper) and every declaration it names is proved in the tree: mark it ✓`);
    for (const x of r.run) {
      const t = read(path.join(tree, x));
      if (t == null) { C.push({ result: r, run: x, missing: true }); notes.push(`${r.ref}: no file ${x}`); continue; }
      const isStake = /STAKE/.test(path.basename(x)) && !/RESULT/i.test(path.basename(x));
      const res = isStake ? resultsOfStake(tree, x) : [x];
      const st = isStake ? x : stakeOfResults(tree, x, t);
      if (st) addStake(st);
      if (!res.length) { C.push({ result: r, run: x, stake: st, results: null }); continue; }
      for (const rr of res) {
        const rt = read(path.join(tree, rr));
        const se = st ? stakes.get(st) : null;
        const fr = (/\bfrozen(?: at)?\s*`?([0-9a-f]{7,40})\b/i.exec(resultsHead(rt)) || [])[1] || (se && se.commit) || null;
        C.push({ result: r, run: x, stake: st, freeze: fr, results: rr, digest: sha(rt).slice(0, 12), instrument: instrumentOf(rt), reproduce: reproductionOf(rt) });
      }
    }
    for (const s of r.stake) addStake(s);
  }
  // a stake whose results a run row found is read, whatever the results file is called
  for (const c of C) if (c.stake && c.results && stakes.has(c.stake)) { const e = stakes.get(c.stake); if (!e.blind && !e.read) { e.read = true; e.readers = [c.results]; } }
  const S = P.results.flatMap((r) => r.source.map((f) => { const t = read(path.join(tree, f)); if (t == null) notes.push(`${r.kind} ${r.number}: no file ${f}`); return { result: r, file: f, digest: t == null ? null : sha(t).slice(0, 12) }; }));
  // dependencies
  const byDecl = new Map(); // Module.last -> label of the result that names it
  for (const r of P.results) for (const d of r.decls) if (d._d) byDecl.set(`${d.module}.${d.name.split(".").pop()}`, r);
  const D = P.results.map((r) => {
    const uses = new Map(); const add = (s, how) => { if (!s || s === r) return; if (!uses.has(s.ref)) uses.set(s.ref, new Set()); uses.get(s.ref).add(how); };
    for (const u of r.uses) { const s = P.results.find((x) => x.label === u || x.ref === u || x.number === u.replace(/^[a-z]+:/, "")); if (s) add(s, "stated"); else notes.push(`${r.ref}: uses ${u}, no such result`); }
    for (const d of r.decls) {
      if (!d._d) continue;
      const own = d._d.file, body = d._d.decl.body, me = `${d.module}.${d.name.split(".").pop()}`;
      for (const [key, s] of byDecl) {
        if (key === me || s === r) continue;
        const i = key.lastIndexOf("."), mod = key.slice(0, i), last = key.slice(i + 1);
        const esc = (w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
        const bare = new RegExp(`(?<![\\w.'])${esc(last)}(?![\\w'])`), qual = new RegExp(`(?<![\\w'])${esc(mod)}\\.${esc(last)}(?![\\w'])`);
        const body1 = body.replace(d._d.decl.full, ""); // the declaration's code without its own name
        if (qual.test(body1) || ((mod === d.module || own.opens.includes(mod)) && bare.test(body1))) add(s, "Lean");
      }
    }
    for (const x of [...r.run, ...r.stake]) { const st = stakes.get(x) || [...stakes.values()].find((e) => C.some((c) => c.result === r && c.stake === e.stake)); for (const w of (st && st.witness) || []) { const parts = w.split("."), last = parts.pop(); for (const [key, s] of byDecl) if (key.endsWith(`.${last}`) && key.startsWith(parts[0] || "")) add(s, "witness"); } }
    if (ix) {
      const mine = r.decls.filter((d) => d._d).map((d) => `theorem:${d.module.split(".").pop()}.${d.name.split(".").pop()}`);
      const recs = uniq(mine.flatMap((n) => (ix.inn.get(n) || []).map((e) => e.from)));
      for (const rec of recs) for (const e of ix.out.get(rec) || []) if (e.kind === "rests_on") for (const e2 of ix.out.get(e.to) || []) if (e2.to.startsWith("theorem:")) { const s = byDecl.get(e2.to.slice(8)) || [...byDecl.entries()].find(([k]) => k.endsWith(`.${e2.to.slice(8)}`) || e2.to.slice(8).endsWith(`.${k.split(".").pop()}`) && k.startsWith(e2.to.slice(8).split(".")[0]))?.[1]; add(s, "graph"); }
    }
    return { result: r, uses: [...uses].map(([ref, how]) => ({ ref, how: [...how] })) };
  });
  const cited = [...stakes.values()].sort((a, b) => a.stake.localeCompare(b.stake));
  return { paper: path.relative(tree, paper) || paper, tree, commit, dirty, questions: cfg.questions || {}, rules: APPENDIX_RULES, results: P.results, F, C, S, P: cited, D, notes, audit: { file: A.file, present: A.present, pinned: A.pinned.size, swept: A.swept } };
}

const fNum = (X) => { const m = new Map(); X.F.forEach((f, i) => m.set(f.result.ref, `F.${i + 1}`)); return m; };
export function appendixRefs(X) { return fNum(X); }

export function renderAppendix(X, opts = {}) {
  const md = renderAppendixMd(X, opts);
  return (opts.format || (/\.tex$/i.test(X.paper || "") ? "tex" : "md")) === "tex" && !X.missing ? mdToTex(md) : md;
}

// ------------------------------------------------------------------ LaTeX: the same appendices as longtables
export const texEscape = (s) => String(s).replace(/\\/g, "\\textbackslash{}").replace(/([&%$#_{}])/g, "\\$1").replace(/~/g, "\\textasciitilde{}").replace(/\^/g, "\\textasciicircum{}");
// code: a path breaks at its slashes (\path, url package); a name breaks after its dots
// code: a path breaks at its slashes and underscores only (\path; the paper sets \UrlBreaks); a name breaks after a dot before a letter, after a slash or an
// underscore, and between a lower-case letter and a capital ("BeatNodes|Complete"); ".." is never split
export const texCode = (c) => (/\//.test(c) && !/\s/.test(c) && !/[{}%#]/.test(c) ? `\\path{${c}}` : `\\texttt{${texEscape(c).replace(/--/g, "-{}-").replace(/(\.(?=[A-Za-z])|\/|\\_|[a-z](?=[A-Z]))/g, "$1\\allowbreak{}")}}`);
export function texInline(s) {
  const out = [];
  for (const part of String(s).split(/(`[^`]*`)/)) {
    if (/^`[^`]*`$/.test(part)) { out.push(texCode(part.slice(1, -1))); continue; }
    out.push(texEscape(part).replace(/✓/g, "\\mkproved{}").replace(/◇/g, "\\mkcomputed{}").replace(/○/g, "\\mkopen{}").replace(/△/g, "\\mkpaper{}").replace(/⚑/g, "\\mkruled{}"));
  }
  // emphasis may span a code span, so it is read on the whole line
  return out.join("").replace(/\*([^*]+)\*/g, "\\textit{$1}");
}
export function mdToTex(lines) {
  const L = [];
  const cells = (l) => l.trim().replace(/^\|/, "").replace(/\|$/, "").split(/(?<!\\)\|/).map((c) => c.replace(/\\\|/g, "|").trim());
  for (let i = 0; i < lines.length; i++) {
    const l = lines[i];
    const h = /^##\s+(.*)$/.exec(l);
    if (h) { L.push(`\\section*{${texInline(h[1])}}`, `\\addcontentsline{toc}{section}{${texInline(h[1])}}`); continue; }
    if (/^\|/.test(l)) {
      const rows = []; while (i < lines.length && /^\|/.test(lines[i])) rows.push(lines[i++]); i--;
      const head = cells(rows[0]), body = rows.slice(2).map(cells);
      // a column's width: first room for its longest piece that cannot break (a typewriter letter counted wider than a
      // text letter; about 125 text letters fill the line at this size), then the rest of the line shared by the
      // columns' longest cells (capped)
      const piece = (c) => Math.max(0, ...String(c || "").split(/\s+/).map((x) => { const code = /`/.test(x), bare = x.replace(/`/g, ""); const parts = !code ? [x] : /\//.test(bare) ? bare.split(/[/_]/) : bare.split(/[/_]|\.(?=[A-Za-z])|(?<=[a-z])(?=[A-Z])/); return Math.max(0, ...parts.map((y) => y.length)) * (code ? 1.45 : 1); }));
      const cols = head.map((_, k) => [head, ...body].map((r) => r[k] || ""));
      const need = cols.map((col) => (Math.max(...col.map(piece)) + 2) / 125);
      const want = cols.map((col) => Math.min(50, Math.max(4, ...col.map((c) => c.length))));
      const free = Math.max(0, 1 - need.reduce((a, b) => a + b, 0)), wt = want.reduce((a, b) => a + b, 0);
      const fr0 = need.map((n, k) => n + free * want[k] / wt), s0 = fr0.reduce((a, b) => a + b, 0), fr = fr0.map((x) => x / s0);
      // the widths sum to the line: each column its share of \linewidth less its own two \tabcolsep, cells ragged right
      const spec = fr.map((x) => `>{\\raggedright\\arraybackslash}p{\\dimexpr ${x.toFixed(4)}\\linewidth-2\\tabcolsep\\relax}`).join("");
      L.push("{\\scriptsize\\setlength{\\tabcolsep}{2pt}", `\\begin{longtable}{${spec}}`, "\\toprule", `${head.map(texInline).join(" & ")} \\\\`, "\\midrule", "\\endhead");
      // every row the same gap below it, however many lines its cells take (a \\noalign space, not a strut)
      for (const r of body) L.push(`${head.map((_, k) => texInline(r[k] || "")).join(" & ")} \\\\ \\addlinespace[6pt]`);
      L.push("\\bottomrule", "\\end{longtable}}");
      continue;
    }
    if (/^- /.test(l)) {
      L.push("{\\small\\raggedright", "\\begin{itemize}"); while (i < lines.length && /^- /.test(lines[i])) L.push(`\\item ${texInline(lines[i++].slice(2))}`); i--; L.push("\\end{itemize}", "\\par}");
      continue;
    }
    L.push(l.trim() ? texInline(l) : "");
  }
  return L;
}

function renderAppendixMd(X, { command = null } = {}) {
  if (X.missing) return [X.missing];
  const L = [];
  const fn = fNum(X);
  // F, headed by the line that says the four appendices are generated, by which command, at which commit
  L.push("## Appendix F. Formal verification", "");
  L.push(`*Appendices F, C, P and D are generated${command ? ` by \`${command}\`` : ""} at repository commit \`${X.commit ? X.commit.slice(0, 12) : "unknown"}\`${X.dirty ? " (with changes not committed)" : ""}, the archived snapshot this paper cites. They are pasted unedited.*`, "");
  L.push(`Each row is a result of the body checked in Lean 4. Status is read from the tree: proved means the declaration stands with no \`sorry\` in its code and its module is in the root import list that CI builds. Axioms are those the audit \`${X.audit.file}\` pins by name, those a printed table records, or the audit's namespace sweep (${X.audit.swept.join(", ") || "none"}), which fails the build on any axiom outside \`propext\`, \`Classical.choice\` and \`Quot.sound\`.`, "");
  L.push("| | result | statement | Lean declaration | module | status | axioms |", "|---|---|---|---|---|---|---|");
  for (const f of X.F) {
    const r = f.result;
    r.decls.forEach((d, k) => L.push(`| ${k ? "" : fn.get(r.ref)} | ${k ? "" : cell(r.ref)} | ${k ? "" : cell(r.name)} | \`${d.name}\` | ${d.module ? `\`CIRISHolon.${d.module}\`` : "none"} | ${d.status === "proved" ? (d.inRoot ? "proved, no sorry" : "proved, no sorry; not in the root import list") : `owed (${d.why})`} | ${cell(d.axioms)} |`));
  }
  const conv = X.results.filter((r) => r.convergent.length);
  if (conv.length) {
    L.push("", "Convergent formal results in other repositories, cited by name (not checked by this view, which reads only this tree):", "", "| result | repository | declaration |", "|---|---|---|");
    for (const r of conv) for (const c of r.convergent) { const k = c.indexOf(":"); L.push(`| ${cell(r.ref)} | ${k > 0 ? cell(c.slice(0, k)) : ""} | \`${k > 0 ? c.slice(k + 1) : c}\` |`); }
  }
  L.push("", `${X.F.length} results, ${X.F.reduce((a, f) => a + f.result.decls.length, 0)} declarations; ${X.F.filter((f) => f.status !== "owed").length} proved, ${X.F.filter((f) => f.status === "owed").length} owed.`, "");
  // C
  L.push("## Appendix C. Computations", "");
  L.push(`Each row is a computation of the body: the registration it was run under (Appendix P), the commit at which the registration was frozen, and the results file with its SHA-256 (first 12 hex digits). Every row is reproduced from the repository at the archived snapshot${X.commit ? ` (commit \`${X.commit.slice(0, 12)}\`)` : ""}: the results file names its instrument, its inputs and its logs, and the commands below are the ones the results files name, with their paths as the results file writes them (from its own directory, or from the place it names).`, "");
  L.push("| result | registration | frozen at | results (sha-256) |", "|---|---|---|---|");
  for (const c of X.C) {
    const r = c.result;
    if (c.missing) { L.push(`| ${cell(r.ref)} | ${cell(c.run)} | | no such file |`); continue; }
    L.push(`| ${cell(r.ref)}${r.name ? ` (${cell(r.name)})` : ""} | ${c.stake ? `\`${c.stake}\`` : "none named"} | ${c.freeze ? `\`${c.freeze.slice(0, 8)}\`` : "none recorded"} | ${c.results ? `\`${c.results}\` (\`${c.digest}\`)` : "no results file yet"} |`);
  }
  const cmds = X.C.filter((c) => !c.missing && c.reproduce);
  if (cmds.length) {
    L.push("", "Commands the results files name:", "");
    for (const c of cmds) L.push(`- ${cell(c.result.ref)}, \`${c.results}\`: \`${cell(c.reproduce.split("\n")[0]).replace(/`/g, "")}\`${c.reproduce.includes("\n") ? " (and the lines that follow it there)" : ""}`);
  }
  if ((X.S || []).length) {
    L.push("", "Records the results are read from that are neither a run nor a registration, with their SHA-256 at the snapshot:", "", "| result | record (sha-256) |", "|---|---|");
    for (const s of X.S) L.push(`| ${cell(s.result.ref)}${s.result.name ? ` (${cell(s.result.name)})` : ""} | \`${s.file}\`${s.digest ? ` (\`${s.digest}\`)` : " (no such file)"} |`);
  }
  L.push("");
  // P
  L.push("## Appendix P. Preregistration", "");
  L.push("Each registration the paper cites, with the date and commit at which it was frozen, and whether a results file reads it. A registration is a file written and committed alone, then frozen, before its run or its measurement. A sealed registration is listed by its question only; it is not opened.", "");
  L.push("| registration | question | frozen | commit | read |", "|---|---|---|---|---|");
  for (const s of X.P) {
    if (s.missing) { L.push(`| \`${s.stake}\` | no such file | | | |`); continue; }
    L.push(`| \`${s.stake}\` | ${cell((X.questions || {})[s.stake] || questionOf(s.title))}${s.blind ? " (sealed)" : ""} | ${s.frozen ? s.date || "date not given" : "not registered as frozen"} | ${s.commit ? `\`${s.commit.slice(0, 8)}\`` : "none recorded"} | ${s.blind ? "sealed, not opened" : s.read ? `read (${s.readers.map((x) => `\`${path.basename(x)}\``).join(", ")})` : "unread"} |`);
  }
  L.push("", `${X.P.length} registrations: ${X.P.filter((s) => s.frozen).length} frozen, ${X.P.filter((s) => s.read).length} read, ${X.P.filter((s) => s.frozen && !s.read && !s.blind).length} frozen and unread, ${X.P.filter((s) => s.blind).length} sealed.`, "");
  // D
  L.push("## Appendix D. Dependencies", "");
  L.push("For each result, the results of this paper it uses: stated in its marker, named in the code of its Lean declarations (Lean), named on its registration's witness line (witness), or reached through the evidence graph, a record grounding on it resting on a record grounding on the other (graph).", "");
  L.push("| result | uses |", "|---|---|");
  for (const d of X.D) L.push(`| ${cell(d.result.ref)}${d.result.name ? ` (${cell(d.result.name)})` : ""} | ${d.uses.length ? d.uses.map((u) => `${u.ref} (${u.how.join(", ")})`).join("; ") : "none"} |`);
  if (X.notes.length) L.push("", "Notes from the generator:", "", ...X.notes.map((n) => `- ${n}`));
  return L;
}

// counts the body by kind and by mark, and the Lean references left in its prose (outside markers)
export function bodyCounts(text) {
  const P = parsePaper(text);
  const byKind = {}, byMark = {};
  for (const r of P.results) { byKind[r.kind] = (byKind[r.kind] || 0) + 1; const k = r.mark ? MARKWORD[r.mark] : "no mark"; byMark[k] = (byMark[k] || 0) + 1; }
  const prose = text.split("\n").slice(0, P.bodyLines).filter((l) => !(P.tex && /^\s*%/.test(l))).join("\n").replace(/<!--[\s\S]*?-->/g, "");
  const leanRefs = [...prose.matchAll(/`[^`]*\b[A-Z][A-Za-z0-9]+\.[a-z_][\w'!?]*`|\b[A-Z][A-Za-z0-9]+\.lean\b|`lean\/[^`]*`/g)].map((m) => m[0]);
  const paths = [...prose.matchAll(/\b(?:conformance|lean|papers|tools|engine)\/[\w./-]+/g)].map((m) => m[0]);
  return { byKind, byMark, leanRefs, paths, total: P.results.length };
}
