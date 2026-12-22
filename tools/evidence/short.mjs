// The short chain, the tool's first view. Everything here is read, by code, from the tree given:
// the page that states the chain (its steps, in its own order and words), the Lean theorem that proves it
// (its binders, their structures' Prop fields, its conclusions and their proof terms, with file:line), and
// the entry points that also carry its steps. Beside each step and each hypothesis it puts what other
// records already say: classes from an evaluation file, classes from a hand audit, and the graph's
// statements, comparisons and ties. It judges nothing; where two sources differ it prints both.
// Which files these are is config (short_chain in config.json), not code.
import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";

const read = (p) => (p && fs.existsSync(p) ? fs.readFileSync(p, "utf8") : null);
const git = (dir, args) => { try { return execFileSync("git", ["-C", dir, ...args], { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }).trim(); } catch { return null; } };
const last = (n) => String(n).split(".").pop();
const uniq = (a) => [...new Set(a)];
const IDENT = /^[A-Za-z][\w']*(\.[A-Za-z_][\w']*)*$/;

// ------------------------------------------------------------------ the page

export function parsePage(text) {
  const lines = text.split("\n");
  const steps = [];
  let cur = null, section = null;
  const flush = () => { if (cur) steps.push(cur); cur = null; };
  for (let i = 0; i < lines.length; i++) {
    const l = lines[i];
    const m = /^\*\*(\d+)\.\s+(.*)$/.exec(l);
    if (/^##\s/.test(l)) { flush(); section = l.replace(/^#+\s*/, ""); continue; }
    if (m && section === null) {
      flush();
      let words = m[2], j = i;
      while (!/\*\*\s*$/.test(words) && j + 1 < lines.length) words += " " + lines[++j].trim();
      cur = { n: Number(m[1]), line: i + 1, words: words.replace(/\*\*\s*$/, "").trim(), head: [], body: [], word: null, owedLines: [], campaigns: [] };
      i = j;
      continue;
    }
    if (!cur) continue;
    const wm = /\*\*(proved|read|owed|run|ruled|measured)\*\*/.exec(l);
    const ticks = [...l.matchAll(/`([^`]+)`/g)].map((x) => x[1]);
    let prefix = null;
    const names = [];
    for (const t of ticks) {
      if (!IDENT.test(t) || !(/\./.test(t) || /_/.test(t))) continue;
      if (t.includes(".")) { prefix = t.split(".").slice(0, -1).join("."); names.push(t); } else names.push(prefix ? `${prefix}.${t}` : t);
    }
    if (!cur.word) { cur.head.push(...names); if (wm) cur.word = wm[1]; if (!wm && !names.length && cur.head.length) cur.word = "none"; }
    else cur.body.push(...names);
    if (/^Owed:/.test(l.trim())) cur.owedLines.push(l.trim());
    cur.campaigns.push(...(l.match(/\b[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)*-\d+[a-z]?\b/g) || []));
  }
  flush();
  for (const s of steps) { s.head = uniq(s.head); s.body = uniq(s.body.filter((x) => !s.head.includes(x))); s.campaigns = uniq([...(s.words.match(/\b[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)*-\d+[a-z]?\b/g) || []), ...s.campaigns]); }
  // the page's own sentence on the theorem's hypotheses
  const hypLine = lines.findIndex((l) => /hypothes[ie]s/.test(l));
  let statedHyps = [];
  if (hypLine >= 0) { const sent = lines.slice(hypLine, hypLine + 2).join(" "); statedHyps = [...sent.matchAll(/`([A-Za-z][\w.]*)`/g)].map((x) => x[1]).filter((x) => /^[A-Z]\w*\.[A-Z]\w*$/.test(x)); }
  const countWord = /in (\w+) links/.exec(text);
  const NUM = { one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9, ten: 10, eleven: 11, twelve: 12 };
  const owedSection = [];
  let inOwed = false;
  for (const l of lines) { if (/^##\s+Owed/.test(l)) { inOwed = true; continue; } if (/^##\s/.test(l)) inOwed = false; if (inOwed && /^- /.test(l)) owedSection.push(l.slice(2)); }
  return { steps, statedHyps, statedCount: countWord ? NUM[countWord[1]] ?? Number(countWord[1]) : null, owedSection };
}

// ------------------------------------------------------------------ the theorem

function splitTop(text, sep) {
  const out = []; let depth = 0, start = 0;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if ("([{⟨".includes(c)) depth++;
    else if (")]}⟩".includes(c)) depth--;
    else if (depth === 0 && text.startsWith(sep, i)) { out.push([start, i]); start = i + sep.length; }
  }
  out.push([start, text.length]);
  return out;
}

export function parseTheorem(text, name, file) {
  const lines = text.split("\n");
  const at = lines.findIndex((l) => new RegExp(`^\\s*theorem\\s+${name}\\b`).test(l));
  if (at < 0) return null;
  let end = at;
  while (end < lines.length && !/:=\s*by\b|:=\s*$/.test(lines[end])) end++;
  // binders, then the statement after the first top-level " :"
  const head = lines[at];
  const binders = [...head.matchAll(/\((\w+)\s*:\s*([^)]+)\)/g)].map((m) => ({ name: m[1], type: m[2].trim(), at: `${file}:${at + 1}` }));
  // conclusions: each top-level conjunct, with its line and the link it sits under
  const chars = []; // [char, line]
  let link = null;
  const marks = [];
  for (let i = at + 1; i <= end; i++) {
    let l = lines[i];
    const mk = /^\s*--\s*(\d+)([a-z]?)\./.exec(l);
    if (mk) { link = Number(mk[1]); marks.push({ link, sub: mk[2], line: i + 1 }); continue; }
    l = l.replace(/--.*$/, "");
    if (i === end) l = l.replace(/:=.*$/, "");
    for (const c of l + " ") chars.push([c, i + 1, link]);
  }
  const s = chars.map((x) => x[0]).join("");
  const conj = splitTop(s, "∧").map(([a, b]) => {
    let a2 = a; while (a2 < b && /\s/.test(s[a2])) a2++;
    return { text: s.slice(a2, b).replace(/\s+/g, " ").trim(), line: chars[a2] ? chars[a2][1] : null, link: chars[a2] ? chars[a2][2] : null };
  }).filter((c) => c.text);
  // the proof: obtain lines name their parts; refine ⟨...⟩ gives one term per conclusion
  const body = lines.slice(end, end + 80).join("\n");
  const alias = {};
  for (const m of body.matchAll(/obtain\s+⟨([^⟩]*)⟩\s*:=\s*([\w.]+)/g)) for (const v of m[1].split(",").map((x) => x.trim())) if (v && v !== "_") alias[v] = m[2];
  const r = body.indexOf("refine ⟨");
  let terms = [];
  if (r >= 0) {
    let depth = 0, i = r + "refine ".length, j = i;
    for (; j < body.length; j++) { if ("([{⟨".includes(body[j])) depth++; else if (")]}⟩".includes(body[j])) { depth--; if (depth === 0) break; } }
    const inner = body.slice(i + 1, j);
    terms = splitTop(inner, ",").map(([a, b]) => inner.slice(a, b).replace(/\s+/g, " ").trim());
  }
  const namesIn = (t) => uniq([...t.matchAll(/[A-Za-z][\w']*(?:\.[A-Za-z_][\w']*)*/g)].map((m) => m[0].replace(/(\.\d+)+$/, ""))
    .map((x) => alias[x] || x).filter((x) => (/_/.test(x) || /\./.test(x)) && !/^(fun|Drive\.walk_adds|Drive\.walk_period32)$/.test(x)));
  conj.forEach((c, i) => { c.proof = terms[i] ?? null; c.names = c.proof ? namesIn(c.proof) : []; c.uses = binders.filter((b) => new RegExp(`\\b${b.name}\\b`).test(c.text + " " + (c.proof || ""))).map((b) => b.name); });
  return { name, file, line: at + 1, endLine: end + 1, binders, conclusions: conj, terms: terms.length, marks };
}

// Prop fields of a structure: a field whose type is a proposition (it relates or quantifies), with its line
export function propFields(text, struct, file) {
  const lines = text.split("\n");
  const at = lines.findIndex((l) => new RegExp(`^\\s*structure\\s+${last(struct)}\\b`).test(l));
  if (at < 0) return null;
  const out = [];
  for (let i = at + 1; i < lines.length; i++) {
    const l = lines[i];
    if (/^\S/.test(l) && l.trim()) break;
    const m = /^\s{2}(\w+)\s*:\s*(.*)$/.exec(l);
    if (!m) continue;
    let type = m[2];
    for (let k = i + 1; k < lines.length && /^\s{4,}\S/.test(lines[k]) && !/^\s*\/--/.test(lines[k]); k++) type += " " + lines[k].trim();
    const isData = /^(ℝ|ℚ|ℕ|ℤ|Prop|Type|Fin \d+|Axis|[A-Z]\w*)( → (ℝ|ℚ|ℕ|ℤ|Fin \d+|[A-Z]\w*))*$/.test(type.trim());
    if (!isData && /[=<≤≠∃∀∧↔]|^[A-Z][\w.]*\s+\S/.test(type)) out.push({ name: m[1], type: type.trim(), at: `${file}:${i + 1}` });
  }
  return out;
}

// ------------------------------------------------------------------ other sources

export function parseAudit(text) {
  if (!text) return null;
  const rows = [];
  for (const l of text.split("\n")) {
    if (!/^\|/.test(l)) continue;
    const c = l.split("|").slice(1, -1).map((x) => x.trim());
    if (c.length < 4 || /^-+$/.test(c[0]) || c[0] === "#") continue;
    const cls = /^(carried|owed|run|ruled|outside(?: the chain)?)\b/.exec(c[2]);
    if (cls) rows.push({ id: c[0], hyp: c[1], cls: cls[1].replace(/ the chain$/, ""), full: c[2], evidence: c.slice(3).join(" | ") });
  }
  return rows;
}

export function parseGantt(text) {
  if (!text) return [];
  const rows = [];
  for (const l of text.split("\n")) {
    const m = /^\|\s*([A-G]\d+[a-z]?(?:\s*(?:,|→|and)\s*[A-G]\d+[a-z]?)*)\s*\|(.*)$/.exec(l);
    if (m) rows.push({ ids: m[1].split(/\s*(?:,|→|and)\s*/), text: m[2] });
  }
  return rows;
}

const campaignKey = (c) => c.toLowerCase().replace(/-(\d)/g, "$1").replace(/-/g, "_");

// ------------------------------------------------------------------ the view

export function buildShort({ tree, ix, config, forward }) {
  const sc = config.short_chain;
  const m = ix.m, g = m._g;
  const pagePath = path.join(tree, sc.page), leanPath = path.join(tree, sc.lean);
  const page = read(pagePath), lean = read(leanPath);
  if (!page || !lean) return { tree, missing: [!page && sc.page, !lean && sc.lean].filter(Boolean) };
  const P = parsePage(page);
  const T = parseTheorem(lean, sc.theorem, sc.lean);
  // the binders' structures, found by name in the Lean folder
  const leanDir = path.dirname(leanPath);
  const findStruct = (type) => {
    const file = type.split(".")[0] + ".lean";
    const p = path.join(leanDir, file);
    const t = read(p);
    return t ? propFields(t, type, path.join(path.dirname(sc.lean), file)) : null;
  };
  const hyps = [];
  for (const b of T ? T.binders : []) {
    const fields = findStruct(b.type) || [];
    for (const f of fields) hyps.push({ binder: b.name, type: b.type, ...f });
  }
  const entry = (sc.entry_points || []).map((e) => ({ ...e, text: read(path.join(tree, e.file)) }));
  const audit = parseAudit(sc.audit ? read(path.join(tree, sc.audit)) : null);
  const gantt = parseGantt(read(path.join(tree, sc.gantt || "GANTT.md")));
  const evalPath = sc.evaluation ? path.resolve(forward || tree, sc.evaluation) : null;
  const evals = evalPath && fs.existsSync(evalPath) ? JSON.parse(fs.readFileSync(evalPath, "utf8")) : null;

  // what the graph holds for a set of names and campaigns
  const statementsFor = (names, campaigns, files = []) => {
    const ids = new Set();
    const shorts = names.map(last).filter((x) => x.length >= 6 && /_/.test(x));
    for (const n of names) for (const e of ix.inn.get(`theorem:${n}`) || []) ids.add(e.from);
    for (const n of names) for (const e of ix.inn.get(`theorem:${n.split(".").slice(-2).join(".")}`) || []) ids.add(e.from);
    const keys = campaigns.map(campaignKey);
    for (const [id, c] of Object.entries(m.chains)) {
      const segs = String(c.experiment || "").split(".");
      if (keys.some((k) => segs.some((s) => s === k || s.startsWith(k + "_")))) ids.add(id);
      else if (shorts.some((s) => new RegExp(`\\b${s}\\b`).test(c.says))) ids.add(id);
      else if (files.length && c.experiment && g.exps.get(c.experiment) && files.includes(path.basename(g.exps.get(c.experiment).report || ""))) ids.add(id);
    }
    return [...ids].filter((id) => m.chains[id]);
  };
  const SEVERITY = [/^rule missed/, /corrects this|contradicts/, /^waits for a person/, /qualifies this/, /sealed (after|unknown)/, /not found in a kept file/, /differs/, /missing/, /./];
  const graphFor = (ids) => {
    const chains = ids.map((id) => ({ chain: m.chains[id], role: null }));
    g.order(chains);
    let met = 0, missed = 0;
    for (const x of chains) for (const k of x.chain.comparisons) { if (k.match === "met") met++; if (k.match === "missed") missed++; }
    let worst = null;
    for (let s = 0; s < SEVERITY.length && !worst; s++) for (const x of chains) { const a = x.chain.against.find((y) => SEVERITY[s].test(y)); if (a) { worst = { statement: x.chain.id, against: a }; break; } }
    const tasks = {};
    for (const x of chains) for (const u of x.chain.uses) if (u.task) tasks[u.task] = (tasks[u.task] || 0) + 1;
    return { statements: ids.length, met, missed, strongest: chains.slice(0, 3).map((x) => x.chain.id), all: chains.map((x) => x.chain.id), worst, tasks };
  };
  const evalFor = (names, words = []) => {
    if (!evals) return null;
    const shorts = uniq(names.map(last).filter((x) => x.length >= 6));
    const hits = evals.filter((e) => { const t = `${e.claim} ${e.evidence} ${e.steelman_calls_it}`; return shorts.some((s) => new RegExp(`\\b${s}\\b`).test(t)) || words.some((w) => t.includes(w)); });
    const by = {};
    for (const h of hits) by[h.class] = (by[h.class] || 0) + 1;
    return { classes: by, claims: hits.map((h) => ({ line: h.line, class: h.class, claim: h.claim, mismatch: h.mismatch || null })) };
  };
  const ganttFor = (names, campaigns) => {
    const shorts = uniq(names.map(last).filter((x) => x.length >= 6));
    return uniq(gantt.filter((r) => campaigns.some((c) => r.text.includes(c)) || shorts.some((s) => r.text.includes(s))).flatMap((r) => r.ids));
  };

  const linkNums = uniq(T ? T.conclusions.map((c) => c.link).filter((x) => x != null) : []);
  const steps = P.steps.map((s) => {
    const cons = T ? T.conclusions.filter((c) => c.link === s.n) : [];
    const leanNames = uniq(cons.flatMap((c) => c.names));
    const pageLast = new Set([...s.head, ...s.body].map(last));
    const leanLast = new Set(leanNames.map(last));
    const notInTheorem = s.head.filter((n) => !leanLast.has(last(n)));
    const notOnPage = leanNames.filter((n) => !pageLast.has(last(n)));
    const names = uniq([...s.head, ...s.body, ...leanNames]);
    const carriedBy = entry.filter((e) => e.text && [...s.head, ...leanNames].some((n) => new RegExp(`\\b${last(n)}\\b`).test(e.text))).map((e) => e.name);
    const ev = evalFor(s.head.length ? s.head : names);
    const gr = graphFor(statementsFor(names, s.campaigns));
    return {
      n: s.n, line: s.line, words: s.words, word: s.word, campaigns: s.campaigns, owed: s.owedLines,
      lean: { conclusions: cons.length, lines: cons.length ? [cons[0].line, cons[cons.length - 1].line] : null, uses: uniq(cons.flatMap((c) => c.uses)), names: leanNames },
      disagree: { notInTheorem, notOnPage, noConclusion: T && !cons.length },
      carriedBy, evaluation: ev, graph: gr, gantt: ganttFor(names, s.campaigns),
    };
  });
  const hyp = hyps.map((h) => {
    const rows = audit ? audit.filter((r) => new RegExp(`\\b${h.name}\\b`).test(`${r.hyp} ${r.evidence}`)) : null;
    const files = rows ? uniq(rows.flatMap((r) => [...r.evidence.matchAll(/`([\w./-]+\.md)(?::\d+)?`/g)].map((x) => path.basename(x[1])))) : [];
    const ev = evalFor([h.name, `${last(h.type)}.${h.name}`]);
    const gr = graphFor(statementsFor([`${last(h.type)}.${h.name}`, h.name], [], files));
    return { ...h, audit: rows ? { classes: uniq(rows.map((r) => r.cls)), rows: rows.map((r) => r.id) } : null, evaluation: ev, graph: gr, gantt: ganttFor([h.name, `${last(h.type)}.${h.name}`], []) };
  });
  const counts = {
    pageSteps: P.steps.length, pageSays: P.statedCount, theoremLinks: linkNums.length, conclusions: T ? T.conclusions.length : 0, proofTerms: T ? T.terms : 0,
    pageHypotheses: P.statedHyps, theoremBinders: T ? T.binders.map((b) => `${b.name} : ${b.type}`) : [], propFields: hyps.length,
  };
  const mismatch = [];
  if (counts.pageSays != null && counts.pageSays !== counts.pageSteps) mismatch.push(`the page says ${counts.pageSays} links and states ${counts.pageSteps}`);
  if (counts.pageSteps !== counts.theoremLinks) mismatch.push(`the page states ${counts.pageSteps} steps; the theorem marks ${counts.theoremLinks} links`);
  if (T && counts.conclusions !== counts.proofTerms) mismatch.push(`the theorem has ${counts.conclusions} conclusions and its proof ${counts.proofTerms} terms`);
  const bTypes = T ? T.binders.map((b) => b.type) : [];
  if (P.statedHyps.length !== bTypes.length || P.statedHyps.some((h) => !bTypes.includes(h))) mismatch.push(`the page names the hypotheses ${P.statedHyps.join(", ") || "none"}; the theorem binds ${bTypes.join(", ") || "none"}`);
  for (const n of linkNums) if (!P.steps.some((s) => s.n === n)) mismatch.push(`the theorem's link ${n} has no step on the page`);

  // the foot, by the sources' own words
  const isChecked = (s) => s.word === "proved" && !s.lean.uses.length && s.lean.conclusions > 0 && (!s.evaluation || Object.keys(s.evaluation.classes).every((c) => c === "derived, checked"));
  const restsOnInput = (s) => s.lean.uses.length > 0 || s.word === "read" || (s.evaluation && Object.keys(s.evaluation.classes).some((c) => /^measured/.test(c)));
  const owed = (s) => s.owed.length > 0 || s.word === "owed" || (s.evaluation && s.evaluation.classes.owed > 0);
  const treeHead = git(tree, ["rev-parse", "HEAD"]), branch = git(tree, ["branch", "--show-current"]);
  const dirty = (git(tree, ["status", "--porcelain", "--untracked-files=no"]) || "").split("\n").filter(Boolean).length;
  const fwdLast = forward ? git(forward, ["log", "-1", "--format=%ci %h", "--", "."]) : null;
  return {
    tree, commit: treeHead, branch, dirty, page: sc.page, lean: sc.lean, theorem: T ? `${T.name} (${sc.lean}:${T.line})` : null,
    audit: audit ? sc.audit : null, evaluation: evals ? path.relative(forward || tree, evalPath) : null,
    counts, mismatch, steps, hypotheses: hyp, pageOwed: P.owedSection.length,
    foot: {
      checked: steps.filter(isChecked).map((s) => s.n), input: steps.filter(restsOnInput).map((s) => s.n), owed: steps.filter(owed).map((s) => s.n),
      latestHarvested: m.latestHarvested, forwardLast: fwdLast,
    },
  };
}

// ------------------------------------------------------------------ text

const W = 120;
const cut = (s, n) => { s = String(s ?? ""); return s.length > n ? s.slice(0, Math.max(s.lastIndexOf(" ", n - 4), n - 20)) + " ..." : s; };
const wrap = (text, indent = "", hang = indent + "   ") => {
  const words = String(text).split(/\s+/); const out = []; let line = indent;
  for (const w of words) { if (line.trim() && (line + " " + w).length > W) { out.push(line); line = hang + w; } else line = line.trim() ? line + " " + w : indent + w; }
  if (line.trim()) out.push(line);
  return out;
};
const classes = (ev) => (ev ? Object.entries(ev.classes).map(([c, n]) => `${c} ${n}`).join(", ") || "no claim cites it" : "no evaluation file");
const graphText = (gr) => gr.statements ? `${gr.statements} statements, met ${gr.met} at most, missed ${gr.missed}` : "nothing on record";
const tasksText = (gr, gantt) => { const t = uniq([...Object.keys(gr.tasks), ...gantt]); return t.length ? t.join(", ") : "none named"; };

export function renderShort(v) {
  if (v.missing) return [`No short chain in ${v.tree}: ${v.missing.join(", ")} not found.`];
  const L = [];
  L.push(`THE SHORT CHAIN: ${v.theorem}, page ${v.page}`);
  L.push(...wrap(`Tree ${v.tree} at ${v.commit ? v.commit.slice(0, 8) : "no commit (not a git tree)"}${v.branch ? ` (${v.branch})` : ""}${v.dirty ? `, ${v.dirty} tracked files differ from that commit` : ""}. Classes from ${v.evaluation || "no evaluation file"}${v.audit ? ` and ${v.audit}` : "; no hand audit in this tree"}. Nothing here is a ruling.`));
  for (const x of v.mismatch) L.push(...wrap(`PAGE AND THEOREM DIFFER: ${x}.`));
  L.push("");
  for (const s of v.steps) {
    L.push(...wrap(`${s.n}. ${cut(s.words, 112)}`, "", "   "));
    const lean = s.lean.conclusions ? `Lean ${s.lean.conclusions} conclusion${s.lean.conclusions > 1 ? "s" : ""} at :${s.lean.lines[0]}${s.lean.lines[1] !== s.lean.lines[0] ? `-${s.lean.lines[1]}` : ""}${s.lean.uses.length ? `, on the hypothesis ${s.lean.uses.join(", ")}` : ""}` : "no conclusion in the theorem";
    L.push(...wrap(`page: ${s.word || "no word"}; ${lean}; also in ${s.carriedBy.join(", ") || "no other entry point"}. Evaluation: ${classes(s.evaluation)}. Graph: ${graphText(s.graph)}. Tasks: ${tasksText(s.graph, s.gantt)}.`, "   "));
    const d = [];
    if (s.disagree.notInTheorem.length) d.push(`page cites, theorem does not use: ${s.disagree.notInTheorem.map(last).join(", ")}`);
    if (s.disagree.notOnPage.length) d.push(`theorem uses, page does not cite: ${s.disagree.notOnPage.map(last).join(", ")}`);
    if (s.word === "proved" && s.evaluation && Object.keys(s.evaluation.classes).some((c) => c !== "derived, checked")) d.push(`page "proved", evaluation also ${Object.keys(s.evaluation.classes).filter((c) => c !== "derived, checked").join(", ")}`);
    if (d.length) L.push(...wrap(`differ: ${uniq(d).join("; ")}`, "   "));
    if (s.owed.length) L.push(...wrap(`page owes: ${cut(s.owed[0].replace(/^Owed:\s*/, ""), 120)}`, "   "));
    if (s.graph.worst) L.push(...wrap(`most against: ${s.graph.worst.statement}: ${cut(s.graph.worst.against, 120)}`, "   "));
  }
  L.push("");
  L.push(...wrap(`HYPOTHESES: the theorem binds ${v.counts.theoremBinders.join(", ")}; their Prop fields, ${v.counts.propFields}:`));
  // hypotheses whose sources say the same are one line
  const groups = [];
  for (const h of v.hypotheses) {
    const a = h.audit ? (h.audit.rows.length ? `audit ${h.audit.classes.join("/")}` : "audit: not listed") : "no audit";
    const rest = `evaluation ${classes(h.evaluation)}; graph ${graphText(h.graph)}; tasks ${tasksText(h.graph, h.gantt)}${h.graph.worst ? `; most against: ${h.graph.worst.statement}: ${cut(h.graph.worst.against, 90)}` : ""}`;
    const key = `${h.binder}\t${a}\t${rest}`;
    let gp = groups.find((x) => x.key === key);
    if (!gp) groups.push((gp = { key, binder: h.binder, a, rest, items: [] }));
    gp.items.push(h);
  }
  for (const gp of groups) {
    const names = gp.items.map((h) => `${h.name} (:${h.at.split(":").pop()}${h.audit && h.audit.rows.length ? `, audit ${h.audit.rows.join(", ")}` : ""})`).join(", ");
    L.push(...wrap(`${gp.binder}: ${names} in ${gp.items[0].at.split(":")[0]}: ${gp.a}; ${gp.rest}`, "  ", "     "));
  }
  L.push("");
  const f = v.foot;
  L.push(...wrap(`By the sources' own words: steps ${f.checked.join(", ") || "none"} proved with no hypothesis and every evaluation claim derived and checked (${f.checked.length}); steps ${f.input.join(", ") || "none"} rest on a read, a measured input or a ruled hypothesis (${f.input.length}); steps ${f.owed.join(", ") || "none"} carry an owed line or claim (${f.owed.length}); the page's Owed section has ${v.pageOwed} items.`));
  L.push(...wrap(`Read: ${v.page} and ${v.lean} in ${v.tree} at ${v.commit || "no commit"}. Stores last added to: harvested ${f.latestHarvested || "unknown"}; forward ${f.forwardLast || "unknown"}. --step N expands a step; --json gives all.`));
  return L;
}

export function renderStep(v, n, m) {
  const s = v.steps.find((x) => x.n === Number(n));
  if (!s) return [`No step ${n} on the page.`];
  const L = [...wrap(`STEP ${s.n} (${v.page}:${s.line}): ${s.words}`)];
  L.push(...wrap(`page word: ${s.word}; campaigns named: ${s.campaigns.join(", ") || "none"}; Lean names: ${s.lean.names.join(", ") || "none"}`, "  "));
  L.push(`  Evaluation claims: ${s.evaluation ? s.evaluation.claims.length : 0}`);
  for (const c of (s.evaluation ? s.evaluation.claims : []).slice(0, 8)) L.push(...wrap(`line ${c.line} [${c.class}]: ${cut(c.claim, 120)}`, "    ", "       "));
  L.push(`  Statements in the graph, strongest first: ${s.graph.statements}`);
  for (const id of s.graph.all.slice(0, 15)) { const c = m.chains[id]; L.push(...wrap(`${id} [${c.kind}, ${c.strength}, ${c.held}]: ${cut(c.says, 110)}`, "    ", "       ")); if (c.against.length) L.push(...wrap(`against: ${cut(c.against[0], 110)}`, "       ")); }
  if (s.graph.all.length > 15) L.push(`    ... ${s.graph.all.length - 15} more (--json)`);
  return L;
}
