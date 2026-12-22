// Views the forward work asked for, so a plan does not repeat a misfit: a misfit across stakes and records, a
// theorem's hypotheses beside what it is cited for, a Lean file's standing, theorems named only in prose, and a lint
// for definitions by cases whose branches are all the same. Read from the tree and the stores; nothing is judged.
import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { execFileSync } from "node:child_process";
import { leanIndex, binders, leanFile, leanTreesOf } from "./clusters.mjs";
import { misfitRegistry, lessonsOf, resolveTheorem, taskOfUse } from "./task.mjs";

const uniq = (a) => [...new Set(a)];
const cut = (s, n = 140) => { s = String(s ?? "").replace(/\s+/g, " ").trim(); return s.length > n ? s.slice(0, n - 1) + "…" : s; };
const sha = (b) => crypto.createHash("sha256").update(b).digest("hex");
const walk = (dir, test, out = []) => { if (!fs.existsSync(dir)) return out; for (const f of fs.readdirSync(dir, { withFileTypes: true })) { if (f.name.startsWith(".") || f.name === "node_modules" || f.name === ".lake") continue; const p = path.join(dir, f.name); if (f.isDirectory()) walk(p, test, out); else if (test(p)) out.push(p); } return out; };
const isBlind = (text) => { const h = text.split("\n").slice(0, 15).join("\n"); return /\bblind\b|sealed (answers?|records?|envelopes?|values?|numbers?)/i.test(h) || /\bSEALED\b|\bBLIND\b/.test(h); };

// stakes in the tree: files whose name says stake, prereg or plan under the record's folders (config legs: stake_glob)
export function stakesIn(tree, cfg = {}) {
  const dirs = (cfg.stake_dirs || ["conformance"]).map((d) => path.join(tree, d));
  const re = new RegExp(cfg.stake_pattern || "(STAKE|PREREG|PLAN)[^/]*\\.md$");
  return dirs.flatMap((d) => walk(d, (p) => re.test(p)));
}

// forward plans: experiment id -> { task, stake path } from their records
export function forwardPlans(m) {
  const byExp = new Map();
  for (const r of m._g.rec.values()) if (r._experiment) { if (!byExp.has(r._experiment)) byExp.set(r._experiment, []); byExp.get(r._experiment).push(r); }
  const out = [];
  for (const [e, rs] of byExp) {
    const tasks = rs.filter((r) => r.type === "use").map(taskOfUse).filter(Boolean);
    const count = {}; for (const t of tasks) count[t] = (count[t] || 0) + 1;
    const top = Object.entries(count).sort((a, b) => b[1] - a[1])[0];
    if (!top || top[1] * 2 <= tasks.length) continue;
    const sp = rs.flatMap((r) => (r.grounds || []).map((g) => g.ref && g.ref.place)).find((p) => p && /STAKE|PREREG|PLAN/i.test(p.path || ""));
    out.push({ experiment: e, task: top[0], stake: sp ? sp.path : null, commit: sp ? sp.commit : null, records: rs });
  }
  return out;
}

// --misfit ID
export function misfitView({ m, tree, id, cfg = {}, v = null }) {
  const reg = misfitRegistry(tree, cfg);
  const row = reg ? reg.rows.get(id) : null;
  const stakes = [];
  for (const f of stakesIn(tree, cfg)) {
    const text = fs.readFileSync(f, "utf8");
    if (isBlind(text)) { if (text.includes(id)) stakes.push({ stake: path.relative(tree, f), blind: true }); continue; }
    if (!text.includes(id)) continue;
    const lines = text.split("\n").filter((l) => l.includes(id));
    const against = uniq(lines.flatMap((l) => l.match(/\b(G\d+[A-Z]?|P\d+[a-z]?|[A-Z][A-Z0-9]+(?:-[A-Z0-9]+)+-\d+)\b/g) || []).filter((x) => x !== id && !/^M-/.test(x)));
    const notApply = lines.some((l) => /not apply/i.test(l));
    stakes.push({ stake: path.relative(tree, f), against, notApply, line: cut(lines[0], 160) });
  }
  // records: lessons naming it, and grounds or links of relation case_of or supports to its registry row
  const recs = [];
  for (const r of m._g.rec.values()) {
    if (r.type === "statement" && r.kind === "lesson" && JSON.stringify(r).includes(id)) recs.push({ id: r.id, how: "a lesson naming it", says: cut(r.says, 120) });
    else if (r.type === "statement" && (r.grounds || []).some((g) => g.role === "case_of" && JSON.stringify(g.ref || {}).includes(id))) recs.push({ id: r.id, how: "a case_of ground", says: cut(r.says, 120) });
    else if (r.type === "link" && JSON.stringify(r.to || {}).includes(id)) recs.push({ id: r.id, how: `a ${r.relation} link to the row`, says: cut(r.because, 120) });
  }
  // forward plans whose stake does not name it while a neighbouring task's plan stake does
  const plans = forwardPlans(m);
  const names = (p) => { if (!p.stake) return null; const f = path.join(tree, p.stake); let t = fs.existsSync(f) ? fs.readFileSync(f, "utf8") : null; if (t == null && p.commit) { try { t = execFileSync("git", ["-C", tree, "show", `${p.commit}:${p.stake}`], { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }); } catch { t = null; } } return t == null || isBlind(t) ? null : t.includes(id); };
  const neigh = (t) => { if (!v) return []; const me = v.all.find((x) => x.id === t); return me ? uniq([...me.requires, ...v.all.filter((x) => x.requires.includes(t)).map((x) => x.id)]) : []; };
  const silent = [];
  for (const p of plans) { if (names(p) !== false) continue; const nb = plans.filter((q) => q !== p && neigh(p.task).includes(q.task) && names(q) === true); if (nb.length) silent.push({ plan: p.experiment, task: p.task, stake: p.stake, neighbours: nb.map((q) => `${q.task} (${q.experiment})`) }); }
  return { id, registry: reg ? reg.file : null, row, stakes, records: recs, silent, plans: plans.length };
}
export function renderMisfit(q) {
  const L = [`MISFIT ${q.id}${q.row ? `: ${q.row.lesson}` : " (not a row of the registry)"}${q.row ? ` (from ${q.row.from}; ${q.registry}:${q.row.line})` : ""}`];
  L.push("", `STAKES THAT NAME IT (${q.stakes.length})`);
  for (const s of q.stakes.slice(0, 20)) L.push(s.blind ? `  ${s.stake}: blind, not opened` : `  ${s.stake}${s.notApply ? " (judged not to apply)" : ""}: against it ${s.against.length ? s.against.join(", ") : "no gate or rule named on its lines"}`);
  if (q.stakes.length > 20) L.push(`  (+${q.stakes.length - 20} more; --json)`);
  L.push("", `RECORDS (${q.records.length})`, ...q.records.slice(0, 15).map((r) => `  ${r.id}: ${r.how}; ${r.says}`));
  L.push("", `FORWARD PLANS THAT DO NOT NAME IT WHILE A NEIGHBOUR'S PLAN DOES (${q.silent.length} of ${q.plans} plans)`, ...q.silent.map((s) => `  ${s.plan} (${s.task}, ${s.stake}): named by ${s.neighbours.join(", ")}`));
  return L;
}

// --hypotheses Theorem: binders and statement from the Lean file, beside every record and stake that cites it
export function statementOf(tree, at) {
  const [f, ln] = at.split(":");
  const lines = fs.readFileSync(leanFile(tree, f), "utf8").split("\n").slice(Number(ln) - 1, Number(ln) + 40).join("\n");
  const end = lines.indexOf(":=");
  const head = end < 0 ? lines : lines.slice(0, end);
  let d = 0, colon = -1;
  for (let i = 0; i < head.length; i++) { const c = head[i]; if ("([{⦃".includes(c)) d++; else if (")]}⦄".includes(c)) d--; else if (c === ":" && d === 0 && i > head.search(/\s/)) { colon = i; break; } }
  return colon < 0 ? null : head.slice(colon + 1).replace(/--[^\n]*/g, "").replace(/\s+/g, " ").trim();
}
export function hypothesesView({ m, tree, name, cfg = {} }) {
  const lx = leanIndex(tree, cfg);
  const keys = [...lx.where.keys()].filter((k) => k === name || k.endsWith(`.${name}`) || name.endsWith(`.${k.split(".").pop()}`) && k.split(".").pop() === name.split(".").pop());
  const key = keys.find((k) => k === name) || keys[0];
  if (!key) return { name, missing: `no theorem ${name} in ${tree}'s Lean files` };
  const at = lx.where.get(key), short = key.split(".").pop();
  const bs = binders(tree, at);
  const statement = statementOf(tree, at);
  const cites = [];
  for (const r of m._g.rec.values()) {
    if (r.type !== "statement") continue;
    const viaGround = (r.grounds || []).some((g) => g.ref && g.ref.place && /\.lean$/.test(g.ref.place.path || "") && resolveTheorem(g.ref.place, tree, lx, r.id).theorem === key);
    const inWords = new RegExp(`\\b${key.replace(/\./g, "\\.")}\\b|\\b${short}\\b`).test(`${r.says || ""} ${(r.about || {}).name || ""}`);
    if (viaGround || inWords) cites.push({ id: r.id, kind: r.kind, how: viaGround ? "grounds on it" : "names it", uses: cut(r.says, 160), when: /cited|leans on|used for|U\d|requirement/i.test(r.when || "") ? cut(r.when, 200) : null });
  }
  const stakes = [];
  for (const f of stakesIn(tree, cfg)) { const t = fs.readFileSync(f, "utf8"); if (isBlind(t)) continue; const ls = t.split("\n").filter((l) => l.includes(short)); if (ls.length) stakes.push({ stake: path.relative(tree, f), lines: ls.slice(0, 3).map((l) => cut(l, 180)) }); }
  return { name: key, at, binders: bs, statement, cites, stakes };
}
export function renderHypotheses(q) {
  if (q.missing) return [q.missing];
  const L = [`THEOREM ${q.name} at ${q.at}`, "BINDERS AND HYPOTHESES (as written)"];
  for (const b of q.binders) L.push(`  (${b.names} : ${b.type})${b.prop ? "  hypothesis" : ""}`);
  if (!q.binders.length) L.push("  none");
  L.push(`CONCLUDES: ${q.statement || "(the statement could not be read)"}`);
  L.push("", `CITED BY RECORDS (${q.cites.length}): what each uses it for`, ...q.cites.slice(0, 15).map((c) => `  ${c.id} [${c.kind}; ${c.how}]: ${c.uses}${c.when ? `\n      when: ${c.when}` : ""}`));
  L.push("", `NAMED IN STAKES (${q.stakes.length})`, ...q.stakes.slice(0, 10).flatMap((s) => [`  ${s.stake}`, ...s.lines.map((l) => `    ${l}`)]));
  L.push("", "Read the conclusion beside each use: a citation that needs more than the conclusion and its hypotheses give is a misfit to raise.");
  return L;
}

// --lean-standing FILE|MODULE [--build]
export function leanStanding({ tree, target, build = false, cacheFile, cfg = {} }) {
  // a file only another tree given holds is read there, root import list included
  { const mod0 = target.endsWith(".lean") ? path.basename(target, ".lean") : target.replace(/^CIRISHolon\./, ""); const rel = path.join("lean", "CIRISHolon", `${mod0}.lean`);
    if (!fs.existsSync(path.join(tree, rel))) { const other = leanTreesOf(tree).find((t) => fs.existsSync(path.join(t, rel))); if (other && other !== path.resolve(tree)) return { ...leanStanding({ tree: other, target, build, cacheFile, cfg }), tree: other }; } }
  const leanDir = path.join(tree, "lean");
  const mod = target.endsWith(".lean") ? path.basename(target, ".lean") : target.replace(/^CIRISHolon\./, "");
  const file = path.join(leanDir, "CIRISHolon", `${mod}.lean`);
  if (!fs.existsSync(file)) return { target, missing: `no ${path.relative(tree, file)} in ${tree}` };
  const text = fs.readFileSync(file, "utf8"), digest = sha(text);
  const root = path.join(leanDir, "CIRISHolon.lean");
  const imported = fs.existsSync(root) ? new RegExp(`^import CIRISHolon\\.${mod}\\s*$`, "m").test(fs.readFileSync(root, "utf8")) : null;
  const code = text.replace(/\/-[\s\S]*?-\//g, "").replace(/--[^\n]*/g, "");
  const sorry = (code.match(/\bsorry\b/g) || []).length, axioms = (code.match(/^\s*axiom\s+\S+/gm) || []).map((l) => l.trim());
  const commit = (() => { try { return execFileSync("git", ["-C", tree, "rev-parse", "--short", "HEAD"], { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }).trim(); } catch { return null; } })();
  const cache = fs.existsSync(cacheFile) ? JSON.parse(fs.readFileSync(cacheFile, "utf8")) : {};
  let built = cache[digest] || null;
  if (build) {
    if (!fs.existsSync(path.join(leanDir, ".lake", "packages"))) built = { state: "not built", why: `no lean/.lake/packages in ${tree}` };
    else {
      const env = { ...process.env, PATH: `${cfg.elan_bin || path.join(process.env.HOME || "", ".elan/bin")}:${process.env.PATH}` };
      try { execFileSync("lake", ["build", `CIRISHolon.${mod}`], { cwd: leanDir, env, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"], timeout: cfg.build_timeout_ms || 1800000 }); built = { state: "built", commit, when: new Date().toISOString() }; }
      catch (e) { const out = `${e.stdout || ""}\n${e.stderr || ""}`; const err = out.split("\n").find((l) => /error/i.test(l)) || cut(out, 200); built = { state: "failed", commit, first: cut(err, 300), when: new Date().toISOString() }; }
      cache[digest] = { ...built, file: path.relative(tree, file) };
      fs.writeFileSync(cacheFile, JSON.stringify(cache, null, 1) + "\n");
    }
  }
  return { file: path.relative(tree, file), digest, imported, sorry, axioms, built, commit };
}
export function renderStanding(q) {
  if (q.missing) return [q.missing];
  const b = q.built;
  return [`LEAN STANDING ${q.file} (sha-256 ${q.digest.slice(0, 12)}, tree at ${q.commit || "?"})`,
    `  imported by the root (lean/CIRISHolon.lean): ${q.imported == null ? "no root file" : q.imported ? "yes" : "no"}`,
    `  sorry: ${q.sorry}; axioms: ${q.axioms.length ? q.axioms.join("; ") : "none"}`,
    `  build: ${!b ? "not built (pass --build to build it here)" : b.state === "built" ? `built here at ${b.commit}` : b.state === "failed" ? `failed at ${b.commit}: ${b.first}` : `${b.state}: ${b.why || ""}`}`];
}

// --theorem in prose: Namespace.name tokens in statements' words that resolve to a declaration in the tree
export function proseTheorems(m, tree, cfg = {}) {
  const lx = leanIndex(tree, cfg);
  const idx = new Map();
  for (const r of m._g.rec.values()) {
    if (r.type !== "statement") continue;
    for (const t of uniq(`${r.says || ""} ${(r.about || {}).name || ""}`.match(/\b[A-Z][A-Za-z0-9]*\.[A-Za-z_][\w']*\b/g) || [])) if (lx.where.has(t)) { if (!idx.has(t)) idx.set(t, []); idx.get(t).push(r.id); }
  }
  return { idx, where: lx.where };
}

// --lean-lint FILE: definitions by cases whose branches are all the same
export function leanLint(tree, target) {
  const f = target.includes("/") ? path.resolve(tree, target) : path.join(tree, "lean/CIRISHolon", target.endsWith(".lean") ? target : `${target}.lean`);
  if (!fs.existsSync(f)) return { file: target, missing: `no ${f}` };
  const lines = fs.readFileSync(f, "utf8").split("\n");
  const warn = [];
  for (let i = 0; i < lines.length; i++) {
    const d = /^\s*(?:noncomputable\s+|private\s+|protected\s+)*(?:def|abbrev)\s+([^\s:(]+)/.exec(lines[i]);
    if (!d) continue;
    const arms = [];
    let j = i + 1, inMatch = /\bmatch\b.*\bwith\s*$/.test(lines[i]);
    for (; j < lines.length && j < i + 80; j++) {
      const l = lines[j];
      if (/^\s*(theorem|lemma|def|abbrev|structure|instance|end|namespace|section|@\[)\b/.test(l)) break;
      const a = /^\s*\|\s*(.+?)\s*=>\s*(.+?)\s*$/.exec(l);
      if (a) arms.push({ pat: a[1], rhs: a[2].replace(/\s+/g, " "), line: j + 1 });
      else if (/\bmatch\b.*\bwith\s*$/.test(l)) inMatch = true;
      else if (arms.length && l.trim() && !/^\s*\|/.test(l) && !/^\s{4,}/.test(l)) break;
    }
    void inMatch;
    if (arms.length >= 2 && new Set(arms.map((a) => a.rhs)).size === 1) warn.push({ def: d[1], line: i + 1, arms: arms.length, rhs: arms[0].rhs });
    else if (arms.length >= 3) { const c = {}; for (const a of arms) c[a.rhs] = (c[a.rhs] || 0) + 1; const top = Object.entries(c).sort((a, b) => b[1] - a[1])[0]; if (top[1] >= arms.length - 1) warn.push({ def: d[1], line: i + 1, arms: arms.length, rhs: top[0], allButOne: true }); }
  }
  return { file: path.relative(tree, f), warnings: warn };
}
export function renderLint(q) {
  if (q.missing) return [q.missing];
  const L = [`LEAN LINT ${q.file}: ${q.warnings.length} definition(s) by cases with branches that do not depend on the case`];
  for (const w of q.warnings) L.push(`  warning: ${q.file}:${w.line} def ${w.def}: ${w.allButOne ? `${w.arms - 1} of ${w.arms}` : `all ${w.arms}`} branches give ${cut(w.rhs, 60)}`);
  return L;
}
