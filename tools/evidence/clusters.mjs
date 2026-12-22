// Statements that are one finding, grouped by code, in two tiers; and a claim followed down four levels.
//
// EXACT: the same finding said more than once. Joined by
//   (1) a repeats or same_evidence link;
//   (2) the same data file (digest) and the same numbers: every named number in numbers[] of one is in the other
//       with equal digits, one of them of four digits or more;
//   (3) the same number (equal digits, four or more, with the same name or unit in numbers[]) in the same
//       conditions (the same run file, else the same `when`);
//   (4) claim records (config clusters.claim_prefix) grounded on exactly the same Lean theorems and records.
// NEAR: the same claim under other conditions. Exact clusters joined by
//   (b) the same campaign family (experiment id, its trailing digits dropped) and a quantity name in numbers[];
//   (d) a ground on the same Lean theorem.
// Claim records never join a near group; supports, tests and qualifies links attach a group to the claim it bears on
// as an edge (printed), so two experiments that bear on one claim stay two groups.
// Wording alone never joins. Every record stays its own file; a cluster is computed each time, never stored.
// A statement says what a report says, not that it is so; met is "at most"; nothing here says a question is answered.
import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { execFileSync } from "node:child_process";
import { theoremOf } from "./graph.mjs";

const hexOf = (d) => (typeof d === "string" ? d.replace(/^sha-256:/, "") : d && d.value ? d.value : null);
const uniq = (a) => [...new Set(a)];
const norm = (s) => String(s ?? "").toLowerCase().replace(/[`*_]/g, "").replace(/\s+/g, " ").trim();
const cut = (s, n = 90) => { s = String(s ?? "").replace(/\s+/g, " "); return s.length > n ? s.slice(0, n - 1) + "…" : s; };
const git = (dir, args) => { try { return execFileSync("git", ["-C", dir, ...args], { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"], maxBuffer: 1 << 28 }).trim(); } catch { return null; } };

class UF {
  constructor() { this.p = new Map(); this.why = new Map(); }
  find(x) { if (!this.p.has(x)) this.p.set(x, x); let r = x; while (this.p.get(r) !== r) r = this.p.get(r); let y = x; while (this.p.get(y) !== r) { const n = this.p.get(y); this.p.set(y, r); y = n; } return r; }
  union(a, b, why) { const ra = this.find(a), rb = this.find(b); if (ra !== rb) this.p.set(rb, ra); const r = this.find(a); const w = this.why.get(r) || new Set(); for (const x of [this.why.get(ra), this.why.get(rb)]) if (x) for (const y of x) w.add(y); w.add(why); this.why.set(r, w); }
  groups(ids) { const g = new Map(); for (const id of ids) { const r = this.find(id); if (!g.has(r)) g.set(r, []); g.get(r).push(id); } return g; }
}

// significant digits of a written number: "0.0205139" -> "205139"; "6.1355e-3" -> "61355"
export function digitsOf(v) {
  const s = String(v).trim().replace(/^[-+]/, "").replace(/[eE].*$/, "").replace(".", "").replace(/^0+/, "");
  return s.replace(/0+$/, "") || "0";
}
// a written number with its magnitude and sign: "0.0205139" -> "2.05139e-2"; the key two equal numbers share
export function numberKey(v) {
  const d = digitsOf(v), x = Number(String(v).trim());
  if (!Number.isFinite(x) || x === 0) return d;
  return `${x.toExponential(Math.max(0, Math.min(20, d.length - 1)))}#${d.length}`;
}
const UNITLESS = new Set(["", "1", "dimensionless", "none", "number", "count"]);
// numbers in a statement: its numbers[] with name and unit; and long numbers in its words, named by what it is about
export function numbersOf(s, minDigits = 5) {
  const out = [];
  for (const n of s.numbers || []) if (n && n.value != null) out.push({ digits: digitsOf(n.value), value: String(n.value), name: norm(n.name), unit: norm(n.unit), from: "numbers" });
  const re = /(?<![\w.^])-?\d+\.\d+(?:[eE]-?\d+)?(?![\w.])/g;
  let m;
  while ((m = re.exec(String(s.says || "")))) { const d = digitsOf(m[0]); if (d.length >= minDigits) out.push({ digits: d, value: m[0], name: norm(s.about && s.about.name), unit: "", from: "says" }); }
  return out;
}

// condition tokens from a statement's `when` and words: the spread a near cluster shows
export function conditionsOf(s, cfg = {}) {
  const t = `${s.when || ""} ${s.says || ""}`;
  const c = {};
  const add = (k, v) => { (c[k] ||= new Set()).add(v); };
  for (const m of t.matchAll(/\b([NL])\s*=\s*(\d+)/g)) add("grid", `${m[1]} = ${m[2]}`);
  for (const m of t.matchAll(/\b(\d{2,4})\s*(?:\^3|³)/g)) add("grid", `${m[1]}^3`);
  for (const m of t.matchAll(/\b(?:λ|lambda|strength|g)\s*=\s*([\d.]+(?:e-?\d+)?)/gi)) add("strength", m[1]);
  for (const m of t.matchAll(/\bamendment\s+(\d+)/gi)) add("amendment", m[1]);
  for (const m of t.matchAll(/\bAMEND(\d+)\b/g)) add("amendment", m[1]);
  for (const m of t.matchAll(/\b(?:axis|direction)\s+([xyz])\b/gi)) add("axis", m[1].toLowerCase());
  for (const m of t.matchAll(/\b(first|second|third|fourth)\s+(?:pass|run)\b/gi)) add("pass", m[1].toLowerCase());
  for (const m of t.matchAll(/\bside\s+(\d+)/gi)) add("side", m[1]);
  for (const w of cfg.machines || []) if (t.toLowerCase().includes(w.toLowerCase())) add("machine", w);
  return c;
}

export function familyOf(expId) {
  if (!expId) return null;
  const segs = String(expId).split(".");
  return segs.map((x, i) => (i === segs.length - 1 || /\d$/.test(x) ? x.replace(/_?\d+[a-z]?$/, "") : x)).join(".");
}

export function buildClusters(m, cfg = {}) {
  const g = m._g;
  const recs = [...g.rec.values()];
  const st = recs.filter((r) => r.type === "statement");
  const byId = new Map(st.map((s) => [s.id, s]));
  const generic = new Set((cfg.generic_names || []).map(norm));
  const claimPrefix = cfg.claim_prefix || null;
  const cmpBy = new Map(), linkBy = new Map();
  for (const r of recs) {
    if (r.type === "comparison" && r.statement) { if (!cmpBy.has(r.statement.record)) cmpBy.set(r.statement.record, []); cmpBy.get(r.statement.record).push(r); }
    if (r.type === "link") for (const e of [r.from && r.from.record, r.to && r.to.record]) if (e) { if (!linkBy.has(e)) linkBy.set(e, []); linkBy.get(e).push(r); }
  }
  const files = (s) => uniq((s.grounds || []).filter((x) => x.ref && x.ref.file).map((x) => hexOf(x.ref.file)));
  const runOf = (s) => { const r = (s.grounds || []).find((x) => x.role === "run" && x.ref && x.ref.file); return r ? hexOf(r.ref.file) : null; };
  const expOf = (s) => { const e = g.expOf(s); return e.id || (s._experiment ? s._experiment : null); };
  const theoremsOf = (s) => uniq((s.grounds || []).map((x) => x.ref && x.ref.place ? theoremOf(x.ref.place) : null).filter(Boolean));
  const restsOn = (s) => uniq((s.grounds || []).filter((x) => x.role === "rests_on" && x.ref && x.ref.record).map((x) => x.ref.record));
  const evidenceOf = (s) => { const f = files(s); if (f.length) return f.map((h) => `sha-256:${h}`); const src = (s.grounds || []).find((x) => x.ref && x.ref.place); return src ? [`${src.ref.place.path}@${String(src.ref.place.commit).slice(0, 8)}`] : [`record:${s.id}`]; };

  // ---- exact
  const E = new UF();
  for (const s of st) E.find(s.id);
  const claimEnd = (id) => claimPrefix && String(id).startsWith(claimPrefix);
  for (const r of recs) if (r.type === "link" && ["repeats", "same_evidence"].includes(r.relation) && byId.has(r.from.record) && byId.has(r.to && r.to.record) && claimEnd(r.from.record) === claimEnd(r.to.record)) E.union(r.from.record, r.to.record, `a ${r.relation} link`);
  const key4 = new Map();
  const put = (M, k, id) => { if (!M.has(k)) M.set(k, []); M.get(k).push(id); };
  const named = (s) => new Set((s.numbers || []).filter((n) => n && n.value != null && (n.name || !UNITLESS.has(norm(n.unit)))).map((n) => `${norm(n.name) || norm(n.unit)}=${numberKey(n.value)}`));
  const dataFiles = (s) => uniq((s.grounds || []).filter((x) => x.role !== "run" && x.ref && x.ref.file).map((x) => hexOf(x.ref.file)));
  const byFile = new Map(), byCond = new Map();
  for (const s of st) {
    if (!named(s).size) continue;
    for (const f of dataFiles(s)) put(byFile, f, s.id);
    put(byCond, `${runOf(s) || `when:${norm(s.when)}`}`, s.id);
    if (claimPrefix && s.id.startsWith(claimPrefix)) { const gr = [...theoremsOf(s), ...restsOn(s)].sort(); if (gr.length) put(key4, gr.join(" "), s.id); }
  }
  for (const s of st) if (claimPrefix && s.id.startsWith(claimPrefix) && !named(s).size) { const gr = [...theoremsOf(s), ...restsOn(s)].sort(); if (gr.length) put(key4, gr.join(" "), s.id); }
  // one restates the other: every named number of the smaller is in the larger, and one of them has four digits or more
  const units = (s) => new Set((s.numbers || []).filter((n) => n && n.value != null && !UNITLESS.has(norm(n.unit))).map((n) => `${norm(n.unit)}=${numberKey(n.value)}`));
  const sameNumber = (a, b) => { for (const f of [named, units]) { const B = f(byId.get(b)); if ([...f(byId.get(a))].some((k) => B.has(k) && Number(k.split("#").pop()) >= 4)) return true; } return false; };
  const restates = (a, b) => { const A = named(byId.get(a)), B = named(byId.get(b)); const [x, y] = A.size <= B.size ? [A, B] : [B, A]; return x.size > 0 && [...x].every((k) => y.has(k)) && [...x].some((k) => Number(k.split("#").pop()) >= 4); };
  const proposed = [];
  const linked = new Set(recs.filter((r) => r.type === "link" && ["repeats", "same_evidence"].includes(r.relation)).map((r) => [r.from.record, r.to.record].sort().join("|")));
  const shared = (a, b) => { const out = []; for (const f of [named, units]) { const B = f(byId.get(b)); for (const k of f(byId.get(a))) if (B.has(k) && Number(k.split("#").pop()) >= 4) { const [q, d] = k.split("="); const n = (byId.get(a).numbers || []).find((x) => numberKey(x.value) === d && (norm(x.name) === q || norm(x.unit) === q)); out.push(`${n ? n.value : d} (${q})`); } } return uniq(out).slice(0, 3).join("; "); };
  for (const [d, ids0] of byFile) { const u = uniq(ids0); for (let i = 0; i < u.length; i++) for (let j = i + 1; j < u.length; j++) if (restates(u[i], u[j]) && E.find(u[i]) !== E.find(u[j])) { E.union(u[i], u[j], "the same evidence file for the same quantity"); proposed.push({ from: u[j], to: u[i], relation: "same_evidence", because: `both rest on the file sha-256:${d} and give ${shared(u[i], u[j])}` }); } }
  for (const [k, ids0] of byCond) { const u = uniq(ids0); for (let i = 0; i < u.length; i++) for (let j = i + 1; j < u.length; j++) if (sameNumber(u[i], u[j]) && E.find(u[i]) !== E.find(u[j])) { const ri = runOf(byId.get(u[i])); E.union(u[i], u[j], "the same number about the same thing in the same conditions"); proposed.push({ from: u[j], to: u[i], relation: ri ? "same_evidence" : "repeats", because: `both give ${shared(u[i], u[j])}${ri ? ` from the run file sha-256:${ri}` : " in the same conditions"}` }); } }
  for (const ids of key4.values()) { const u = uniq(ids); for (const id of u.slice(1)) E.union(u[0], id, "claim records grounded on the same theorems and records"); }

  const found = (s) => s.found || s.harvested || "9999";
  const metBefore = (id) => (cmpBy.get(id) || []).some((c) => c.sealed === "before" && c.match === "met");
  const canonicalOf = (ids) => [...ids].sort((a, b) => (metBefore(b) - metBefore(a)) || String(found(byId.get(a))).localeCompare(String(found(byId.get(b)))) || a.localeCompare(b))[0];
  const cmpSummary = (ids) => {
    const cs = ids.flatMap((id) => cmpBy.get(id) || []);
    return { before: cs.filter((c) => c.sealed === "before").length, after: cs.filter((c) => c.sealed === "after").length, met: cs.filter((c) => c.match === "met").length, missed: cs.filter((c) => c.match === "missed").length, metBefore: cs.filter((c) => c.match === "met" && c.sealed === "before").length };
  };
  const againstOf = (ids) => {
    const set = new Set(ids), out = [];
    for (const id of ids) for (const l of linkBy.get(id) || []) if (["contradicts", "corrects", "qualifies"].includes(l.relation) && l.to.record === id && !set.has(l.from.record)) out.push(`${l.from.record} ${l.relation} ${id}`);
    for (const id of ids) for (const c of cmpBy.get(id) || []) if (c.match === "missed") out.push(`${id}: missed "${cut(c.clause, 50)}"`);
    return uniq(out);
  };
  const describe = (ids, why) => {
    const canon = canonicalOf(ids);
    const ev = uniq(ids.flatMap((id) => evidenceOf(byId.get(id)))), ex = uniq(ids.map((id) => expOf(byId.get(id))).filter(Boolean));
    return { canonical: canon, says: byId.get(canon).says, members: ids.length, ids: [...ids].sort(), experiments: ex, evidence: ev, comparisons: cmpSummary(ids), against: againstOf(ids), how: why ? [...why] : [] };
  };
  const exact = [];
  for (const [r, ids] of E.groups(st.map((s) => s.id))) exact.push({ ...describe(ids, E.why.get(r)), tier: "exact" });
  exact.sort((a, b) => b.members - a.members || a.canonical.localeCompare(b.canonical));
  exact.forEach((c, i) => { c.id = `x${i + 1}`; });
  const exactOf = new Map(); for (const c of exact) for (const id of c.ids) exactOf.set(id, c);

  // ---- near
  const N = new UF();
  for (const c of exact) N.find(c.id);
  const joinBy = (M, why) => { for (const ids of M.values()) { const u = uniq(ids.map((id) => exactOf.get(id).id)); for (const x of u.slice(1)) N.union(u[0], x, why); } };
  // near duplicates only among statements of one quantity: the same campaign family and quantity name, or the same
  // Lean theorem. A claim record never joins: links attach groups to the claims they bear on, as edges.
  const isClaim = (id) => claimPrefix && id.startsWith(claimPrefix);
  const kb = new Map(), kd = new Map();
  for (const s of st) {
    if (isClaim(s.id)) continue;
    const fam = familyOf(expOf(s));
    if (fam) for (const n of s.numbers || []) if (n && n.name) put(kb, `${fam}|${norm(n.name)}`, s.id);
    for (const t of theoremsOf(s)) put(kd, t, s.id);
  }
  joinBy(kb, "the same campaign family and quantity name");
  joinBy(kd, "a ground on the same Lean theorem");
  const near = [];
  for (const [r, xs] of N.groups(exact.map((c) => c.id))) {
    const ids = xs.flatMap((x) => exact.find((c) => c.id === x).ids);
    const d = describe(ids, N.why.get(r));
    const cond = {};
    for (const id of ids) for (const [k, vs] of Object.entries(conditionsOf(byId.get(id), cfg))) for (const v of vs) (cond[k] ||= new Set()).add(v);
    // members that disagree: a met and a missed comparison, a contradicts or corrects link inside, or one quantity with two values
    const dis = [];
    const cs = cmpSummary(ids); if (cs.met && cs.missed) dis.push(`${cs.met} met and ${cs.missed} missed`);
    const set = new Set(ids);
    for (const id of ids) for (const l of linkBy.get(id) || []) if (["contradicts", "corrects"].includes(l.relation) && l.from.record === id && set.has(l.to.record)) dis.push(`${l.from.record} ${l.relation} ${l.to.record}`);
    const byName = new Map();
    for (const id of ids) for (const n of byId.get(id).numbers || []) if (n && n.name) { const k = `${norm(n.name)}|${norm(n.unit)}|${norm(byId.get(id).when)}`; if (!byName.has(k)) byName.set(k, new Set()); byName.get(k).add(String(n.value)); }
    for (const [k, vs] of byName) if (vs.size > 1) dis.push(`${k.split("|")[0]}: ${[...vs].join(", ")}`);
    const edges = uniq(ids.flatMap((id) => (linkBy.get(id) || []).map((l) => { const o = l.from.record === id ? l.to && l.to.record : l.from.record; return o && !set.has(o) ? `${l.relation} ${l.from.record === id ? "→" : "←"} ${o}` : null; }).filter(Boolean)));
    near.push({ ...d, tier: "near", exact: xs, edges, conditions: Object.fromEntries(Object.entries(cond).map(([k, v]) => [k, [...v].sort()])), disagree: uniq(dis) });
  }
  near.sort((a, b) => b.members - a.members || a.canonical.localeCompare(b.canonical));
  near.forEach((c, i) => { c.id = `n${i + 1}`; });
  const nearOf = new Map(); for (const c of near) for (const id of c.ids) nearOf.set(id, c);

  const multi = exact.filter((c) => c.members >= 2);
  const stats = {
    statements: st.length,
    exact: { clusters: exact.length, ofTwoOrMore: multi.length, absorbed: multi.reduce((a, c) => a + c.members - 1, 0) },
    near: { clusters: near.length, ofTwoOrMore: near.filter((c) => c.members >= 2).length, absorbed: near.filter((c) => c.members >= 2).reduce((a, c) => a + c.members - 1, 0), largest: near[0] ? near[0].members : 0 },
    // statements counted as more than one confirmation that rest on one piece of evidence
    singleRun: multi.filter((c) => c.evidence.length === 1).length,
    singleRunConfirmations: multi.filter((c) => c.evidence.length === 1 && c.ids.filter((id) => (cmpBy.get(id) || []).some((k) => k.match === "met")).length >= 2).length,
    proposedLinks: 0,
  };
  const newLinks = proposed.filter((p) => !linked.has([p.from, p.to].sort().join("|")));
  stats.proposedLinks = newLinks.length;
  const model = { stats, exact, near, links: newLinks };
  Object.defineProperty(model, "_c", { enumerable: false, value: { byId, exactOf, nearOf, cmpBy, linkBy, files, runOf, expOf, theoremsOf, restsOn, evidenceOf, cmpSummary } });
  return model;
}

// ------------------------------------------------------------------ text

const line = (c) => `${c.id}  ${c.members} statement${c.members > 1 ? "s" : ""}, ${c.experiments.length} experiment${c.experiments.length === 1 ? "" : "s"}, ${c.evidence.length} piece${c.evidence.length === 1 ? "" : "s"} of evidence | ${c.comparisons.metBefore} met at most sealed before, ${c.comparisons.missed} missed${c.against.length ? ` | against: ${c.against.length}` : ""}${c.disagree && c.disagree.length ? ` | disagree: ${c.disagree.length}` : ""}\n      ${c.canonical}: ${cut(c.says, 110)}`;

export function renderClusters(C, { near = false, top = 10 } = {}) {
  const s = C.stats, L = [];
  L.push(`CLUSTERS of ${s.statements} statements, by code (exact: one finding said again; near: one claim under other conditions). Computed each time; no record is merged.`);
  L.push(`Exact: ${s.exact.clusters} clusters, ${s.exact.ofTwoOrMore} of two or more, absorbing ${s.exact.absorbed} statements. Near: ${s.near.ofTwoOrMore} clusters of two or more, absorbing ${s.near.absorbed}; the largest has ${s.near.largest}.`);
  L.push(`${s.singleRun} exact clusters of two or more rest on a single piece of evidence; in ${s.singleRunConfirmations} of them two or more members each count a met rule, which is one run counted more than once.`);
  L.push(`Link records the format allows and the store lacks (repeats or same_evidence, by rule 2 or 3): ${s.proposedLinks}.`);
  const list = near ? C.near : C.exact;
  L.push("", `${near ? "NEAR" : "EXACT"}: the ${top} largest (canonical: a member with a rule sealed before and met, else the earliest found)`);
  for (const c of list.slice(0, top)) {
    L.push(line(c));
    if (c.how.length) L.push(`      formed by: ${c.how.join("; ")}`);
    if (near && Object.keys(c.conditions).length) L.push(`      conditions: ${Object.entries(c.conditions).map(([k, v]) => `${k} ${v.slice(0, 6).join(", ")}${v.length > 6 ? ` (+${v.length - 6})` : ""}`).join("; ")}`);
  }
  return L;
}

export function renderCluster(C, id) {
  const c = [...C.exact, ...C.near].find((x) => x.id === id);
  if (!c) return [`no cluster ${id}`];
  const { byId, cmpBy, evidenceOf, expOf } = C._c;
  const L = [line(c), `formed by: ${c.how.join("; ") || "one statement"}`];
  if (c.conditions) L.push(`conditions: ${Object.entries(c.conditions).map(([k, v]) => `${k} ${v.join(", ")}`).join("; ") || "none read"}`);
  if (c.disagree && c.disagree.length) L.push(`members that disagree (they stay): ${c.disagree.join("; ")}`);
  if (c.edges && c.edges.length) L.push(`edges to records outside (links, not joins): ${c.edges.slice(0, 8).join("; ")}${c.edges.length > 8 ? ` (+${c.edges.length - 8})` : ""}`);
  if (c.against.length) L.push(`against: ${c.against.slice(0, 8).join("; ")}${c.against.length > 8 ? ` (+${c.against.length - 8})` : ""}`);
  L.push("MEMBERS");
  for (const m of c.ids) {
    const s = byId.get(m), cs = cmpBy.get(m) || [];
    L.push(`  ${m === c.canonical ? "*" : " "} ${m} [${s.strength || "?"}; ${expOf(s) || "no experiment"}; ${evidenceOf(s).map((e) => e.slice(0, 18)).join(", ")}]${cs.length ? ` rules: ${cs.map((k) => `${k.sealed}/${k.match || k.state}`).join(", ")}` : ""}`);
    L.push(`      ${cut(s.says, 120)}`);
  }
  return L;
}

// the link records the format allows, under <forward>/graph.clusters/records
export function writeLinks(dir, links, author) {
  fs.mkdirSync(dir, { recursive: true });
  const out = [];
  for (const l of links) {
    const h = crypto.createHash("sha256").update(`${l.from}|${l.relation}|${l.to}`).digest("hex").slice(0, 10);
    const id = `graph.clusters.${l.from}.${l.relation}.${h}`;
    const rec = { spec: "ciris/study/0", type: "link", id, author, from: { record: l.from }, relation: l.relation, to: { record: l.to }, because: l.because };
    const f = path.join(dir, `${id}.json`);
    fs.writeFileSync(f, JSON.stringify(rec, null, 1) + "\n");
    out.push(f);
  }
  return out;
}

// ------------------------------------------------------------------ four levels: claim, proof, evidence, experiments

export const LEVELS = ["claim", "proof", "evidence", "experiments"];

const memo = new Map();
const once = (k, f) => { if (!memo.has(k)) memo.set(k, f()); return memo.get(k); };
// more trees whose Lean files count with a primary tree's (the trees given after it); a name the primary holds is its
const leanMore = new Map();
export function setLeanTrees(primary, more) { leanMore.set(path.resolve(primary), (more || []).map((d) => path.resolve(d))); memo.clear(); }
export const leanTreesOf = (tree) => [path.resolve(tree), ...(leanMore.get(path.resolve(tree)) || [])];
// a file a Lean index names, in the first of the trees that holds it
export function leanFile(tree, rel) { for (const t of leanTreesOf(tree)) { const p = path.join(t, rel); if (fs.existsSync(p)) return p; } return path.join(tree, rel); }
export function leanIndex(tree, cfg) {
  return once(`lean|${tree}|${cfg.lean_dir}|${leanTreesOf(tree).join(",")}`, () => {
    const [first, ...more] = leanTreesOf(tree).map((t) => leanIndex0(t, cfg));
    for (const x of more) for (const [k, at] of x.where) if (!first.where.has(k)) first.where.set(k, at);
    return first;
  });
}
function leanIndex0(tree, cfg) {
  const dir = path.join(tree, cfg.lean_dir || "lean/CIRISHolon");
  const where = new Map();
  if (!fs.existsSync(dir)) return { where, dir: null };
  const walk = (d) => { for (const f of fs.readdirSync(d, { withFileTypes: true })) { const p = path.join(d, f.name); if (f.isDirectory()) walk(p); else if (f.name.endsWith(".lean")) { const lines = fs.readFileSync(p, "utf8").split("\n"); lines.forEach((l, i) => { const m = /^\s*(?:private\s+)?(?:theorem|lemma)\s+([^\s:(\[{]+)/.exec(l); if (m) { const k = `${path.basename(p, ".lean")}.${m[1].split(".").pop()}`; if (!where.has(k)) where.set(k, `${path.relative(tree, p)}:${i + 1}`); } }); } } };
  walk(dir);
  return { where, dir };
}
// a theorem's binders, read from its header up to the colon at depth zero
export function binders(tree, at) {
  const [f, ln] = at.split(":");
  const lines = fs.readFileSync(leanFile(tree, f), "utf8").split("\n").slice(Number(ln) - 1, Number(ln) + 40).join("\n");
  let depth = 0, end = lines.length;
  const start = lines.search(/\s[(\[{]/);
  for (let i = Math.max(0, start); i < lines.length; i++) { const c = lines[i]; if ("([{⦃".includes(c)) depth++; else if (")]}⦄".includes(c)) depth--; else if (c === ":" && depth === 0 && lines[i + 1] !== "=") { end = i; break; } }
  const head = lines.slice(0, end), out = [];
  for (const m of head.matchAll(/[(\[{]\s*([^\s:()]+(?:\s+[^\s:()]+)*)\s*:\s*([^()\[\]{}]+(?:\([^()]*\)[^()\[\]{}]*)*)[)\]}]/g)) {
    const type = m[2].trim().replace(/\s+/g, " ");
    out.push({ names: m[1], type, prop: /[=≤<≥>≠∧∨↔¬∀∃∈]/.test(type) });
  }
  return out;
}
function duplicatesOf(tree, cfg) { return once(`dups|${tree}`, () => duplicatesOf0(tree, cfg)); }
function duplicatesOf0(tree, cfg) {
  const d = cfg.lean_duplicates; if (!d) return null;
  const txt = git(tree, ["show", `${d.branch}:${d.json}`]);
  if (!txt) return null;
  try { return { ...JSON.parse(txt), _from: `${d.json} on ${d.branch}` }; } catch { return null; }
}

export function findClaim(C, q, cfg) {
  const { byId } = C._c, pre = cfg.claim_prefix || "";
  if (byId.has(q)) return [q];
  const n = /^\d+$/.test(String(q)) ? Number(q) : null;
  if (n != null) return [...byId.keys()].filter((id) => id.startsWith(`${pre}l${n}.`)).sort();
  return [...byId.keys()].filter((id) => id.startsWith(pre) && id.includes(q)).sort();
}

// The rows of an evaluation (each with a line and the claim's words) belong to the records they were written for: the
// records of the claims' folder as it was first committed (git: the commit that added the folder), whose id carries the
// row's line. At one line, rows pair with them by equal words first, then by the most words shared (a reworded
// sentence keeps its row), and an original record left over takes its line's first row; a record added later (a
// re-harvest's new passage at that line) gets no row.
const wordsOf = (t) => new Set(norm(t).toLowerCase().split(/[^a-z0-9]+/).filter((w) => w.length > 2));
export function assignRows(rows, records, original = null) {
  const out = new Map();
  const lineOf = (id) => Number((/\bl(\d+)\./.exec(id) || [])[1]) || null;
  const byLine = new Map(); for (const r of rows) { if (!byLine.has(r.line)) byLine.set(r.line, []); byLine.get(r.line).push(r); }
  const recByLine = new Map(); for (const x of records) { const n = lineOf(x.id); if (n == null || (original && !original.has(x.id))) continue; if (!recByLine.has(n)) recByLine.set(n, []); recByLine.get(n).push(x); }
  for (const [n, rs] of byLine) {
    const cands = (recByLine.get(n) || []).slice(); const left = rs.slice();
    for (const r of rs) { const k = cands.findIndex((x) => norm(x.says) === norm(r.claim)); if (k >= 0) { out.set(cands[k].id, r); cands.splice(k, 1); left.splice(left.indexOf(r), 1); } }
    const pairs = [];
    for (const r of left) for (const x of cands) { const a = wordsOf(r.claim), b = wordsOf(x.says); const both = [...a].filter((w) => b.has(w)).length; pairs.push({ r, x, j: both / Math.max(1, a.size + b.size - both) }); }
    pairs.sort((p, q) => q.j - p.j);
    const usedR = new Set(), usedX = new Set();
    for (const p of pairs) { if (p.j <= 0 || usedR.has(p.r) || usedX.has(p.x.id)) continue; out.set(p.x.id, p.r); usedR.add(p.r); usedX.add(p.x.id); }
    // an original record left without a row of its own takes its line's first row, as it was written against it
    for (const x of recByLine.get(n) || []) if (!out.has(x.id)) out.set(x.id, rs.find((r) => norm(r.claim) === norm(x.says)) || rs[0]);
  }
  return out;
}
// the record ids in a records folder at the commit that first added it
export function originalIds(dir) {
  const c = (git(dir, ["log", "--diff-filter=A", "--reverse", "--format=%H", "--", "."]) || "").split("\n")[0];
  if (!c) return null;
  const names = git(dir, ["ls-tree", "--name-only", c, "--", "."]);
  return names ? new Set(names.split("\n").filter((n) => n.endsWith(".json")).map((n) => path.basename(n, ".json"))) : null;
}
function rowFor(rows, claim, byId, cfg, key, dirOf) {
  if (!rows || !rows.length) return null;
  const pre = cfg.claim_prefix || "";
  const M = once(`rows|${key}|${byId.size}`, () => {
    const recs = [...byId.values()].filter((x) => x.id && x.id.startsWith(pre));
    const dirs = [...new Set(recs.map(dirOf).filter(Boolean))];
    let original = null;
    for (const d of dirs) { const o = originalIds(d); if (o) { original = original || new Set(); for (const id of o) original.add(id); } }
    return assignRows(rows, recs, original);
  });
  return M.get(claim) || null;
}

export function drill(C, m, { claim, tree, forward, cfg }) {
  const { byId, exactOf, nearOf, cmpBy, linkBy, restsOn, theoremsOf, expOf, evidenceOf } = C._c;
  const s = byId.get(claim);
  const lineNo = Number((/\bl(\d+)\./.exec(claim) || [])[1]) || null;
  const rd = (f) => once(`json|${forward}|${f}`, () => { const p = path.resolve(forward || ".", f || ""); return f && fs.existsSync(p) ? JSON.parse(fs.readFileSync(p, "utf8")) : null; });
  const evals = rd(cfg.evaluation) || [], delta = rd(cfg.delta);
  // evaluation rows and plan ties are keyed to the record they were written for, never to a bare line number
  const dirOf = (x) => { const r = m._g.rec.get(x.id); if (!r || !r._file) return null; const root = r._store || (m._g.fwd && m._g.fwd.root) || forward; return root ? path.dirname(path.join(root, r._file)) : null; };
  const ev = rowFor(evals, claim, byId, cfg, `ev|${forward}`, dirOf);
  const tie = delta ? rowFor(delta.ties, claim, byId, cfg, `tie|${forward}`, dirOf) : null;
  const usesAll = once("uses", () => { const u = new Map(); for (const r of m._g.rec.values()) if (r.type === "use" && r.statement) { if (!u.has(r.statement.record)) u.set(r.statement.record, []); u.get(r.statement.record).push(r); } return u; });
  const uses = (usesAll.get(claim) || []).map((u) => ({ task: String(u.task).replace(/^.*GANTT\.md\s+/, "").split(":")[0], role: u.role }));
  const siblings = [...byId.keys()].filter((id) => lineNo && id.startsWith(`${cfg.claim_prefix || ""}l${lineNo}.`) && id !== claim);
  // PROOF
  const lx = leanIndex(tree, cfg), dups = duplicatesOf(tree, cfg);
  const named = uniq([...theoremsOf(s).map((t) => t.replace(/^theorem:/, "")), ...String(ev ? `${ev.evidence} ${ev.carries}` : "").match(/\b[A-Z][A-Za-z0-9]+\.[a-z_][\w']*/g) || []]).filter((t) => lx.where.has(t) || theoremsOf(s).includes(`theorem:${t}`));
  const proofs = named.map((t) => {
    const at = lx.where.get(t) || null;
    const short = t.split(".").pop(), file = t.split(".")[0];
    const folded = [];
    if (dups) {
      for (const r of dups.restatements || []) if (r.target && r.target.includes(`.${short}`) && r.target.startsWith(`${file}.lean`)) folded.push(`${r.at} (restates it)`);
      for (const c of dups.sameStatement || []) if (c.members.some((x) => x.startsWith(`${file}.lean`) && x.endsWith(`.${short}`))) for (const x of c.members) if (!x.endsWith(`.${short}`) || !x.startsWith(`${file}.lean`)) folded.push(`${x} (same statement)`);
    }
    // inputs the theorem takes: its binders whose type is a structure (config clusters.lean_inputs says which kind)
    const hyps = at ? binders(tree, at).map((b) => { const st = (dups && dups.structures || []).find((x) => x.name === b.type.split(".").pop()); const kind = (cfg.lean_inputs || {})[b.type.split(".").pop()] || (st ? "structure" : b.prop ? "hypothesis" : null); return kind ? { ...b, kind, fields: st ? st.fields.length : null, structAt: st ? st.at : null } : null; }).filter(Boolean) : [];
    let conjuncts = null;
    if (dups && cfg.chain_theorem === t && dups.shortChain) conjuncts = { count: dups.shortChain.length, statedElsewhere: dups.shortChain.filter((c) => (c.statedBy || []).length > 1).length };
    return { theorem: t, at, corollaries: uniq(folded), inputs: hyps, conjuncts };
  });
  const inputs = restsOn(s).map((id) => ({ record: id, strength: byId.get(id) ? byId.get(id).strength : "not in a store here", says: byId.get(id) ? byId.get(id).says : null }));
  const cls = (ev && ev.class) || (tie && tie.class) || null;
  const ruled = uniq((String(ev ? `${ev.evidence} ${ev.carries}` : "").match(/ruled \d{4}-\d{2}-\d{2}|Ruled\.\w+/g)) || []);
  const pureIdentification = /theory/.test(cls || "") && !proofs.length && !inputs.length;
  for (const t of proofs) for (const b of t.inputs) if (b.kind !== "hypothesis" && b.kind !== "structure") inputs.push({ record: `${b.type} (a ${b.kind} input of ${t.theorem})`, strength: b.kind, says: null, lean: true });
  // EVIDENCE
  const evidence = inputs.map((inp) => {
    const x = exactOf.get(inp.record), n = nearOf.get(inp.record);
    if (inp.lean) return { record: inp.record, lean: true };
    if (!x) return { record: inp.record, missing: true };
    const cs = n.ids.flatMap((id) => (cmpBy.get(id) || []).map((c) => ({ statement: id, clause: c.clause, sealed: c.sealed, match: c.match || c.state, verdict: c.verdict || null })));
    return { record: inp.record, exact: { id: x.id, members: x.members, evidence: x.evidence.length, experiments: x.experiments }, near: { id: n.id, members: n.members, how: n.how, conditions: n.conditions, disagree: n.disagree, experiments: n.experiments, evidence: n.evidence.length }, comparisons: cs, against: n.against };
  });
  // EXPERIMENTS
  const expIds = uniq(evidence.flatMap((e) => (e.exact ? e.exact.experiments : [])));
  const sealedRows = once("sealed", () => readSealed(m, cfg));
  const experiments = expIds.map((id) => {
    const e = m._g.exps.get(id);
    if (!e) return { id, missing: "no experiment record in the stores (a forward experiment, or a cited copy)" };
    const plans = (Array.isArray(e.expected) ? e.expected : []).map((p) => ({ plan: p.plan, sha256: p.sha256, first_on_record: p.first_on_record || "", before_the_report: p.before_the_report }));
    const stem = path.basename(e.report || "", ".md").replace(/_RESULTS?$/i, "").toLowerCase();
    const dir = path.dirname(e.report || "");
    const kept = once(`kept|${id}`, () => [...m._g.fileByDigest.values()].filter((f) => f.at && (f.at.startsWith(`${dir}/${stem}/`) || f.at.startsWith(`${dir}/${stem}_`))));
    const checks = kept.slice(0, cfg.files_checked || 40).map((f) => ({ at: f.at, digest: hexOf(f.digest), state: m._g.checkFile(hexOf(f.digest), `${f.at} ${f.commit ? "" : ""}`.trim()).state }));
    const states = {}; for (const c of checks) states[c.state] = (states[c.state] || 0) + 1;
    const byExp = once("byExp", () => { const b = new Map(); for (const x of byId.values()) { const e = expOf(x); if (!e) continue; if (!b.has(e)) b.set(e, []); b.get(e).push(x); } return b; });
    const mine = byExp.get(id) || [];
    const ks = mine.flatMap((x) => cmpBy.get(x.id) || []);
    const runs = { statements: mine.length, before: ks.filter((k) => k.sealed === "before").length, after: ks.filter((k) => k.sealed === "after").length, met: ks.filter((k) => k.match === "met").length, missed: ks.filter((k) => k.match === "missed").length, planned: ks.reduce((a, k) => a + ((k.runs && Number(k.runs.planned)) || 0), 0), finished: ks.reduce((a, k) => a + ((k.runs && Number(k.runs.finished)) || 0), 0) };
    const rowsSealed = sealedRows.get(id) || null;
    const again = uniq(n2(e.rerun) ? [n2(e.rerun)] : []);
    return { id, asked: e.asked, report: e.report, report_sha256: e.report_sha256, stake: plans[0] || null, amendments: plans.slice(1), freeze: rowsSealed ? { plan_commit: rowsSealed.plan_commit, plan_first_on_record: rowsSealed.plan_first_on_record } : null, comparisons: runs, kept: { count: kept.length, checked: checks.length, states, sample: checks.slice(0, 5) }, runAgain: again.length ? again : ["not run again here"] };
  });
  return {
    claim: { id: claim, says: s.says, line: lineNo, class: cls, verdict: tie ? tie.verdict : null, tasks: uniq([...(tie ? tie.tasks : []), ...uses.map((u) => u.task)]), uses, mismatch: ev ? ev.mismatch || null : null, load_bearing: ev ? ev.load_bearing : null, siblings, against: uniq(evidence.flatMap((e) => (e.against || []).concat(e.near && e.near.disagree ? e.near.disagree.map((d) => `disagree: ${d}`) : []))) },
    proof: { theorems: proofs, duplicates: dups ? dups._from : null, inputs, identification: /theory/.test(cls || "") ? "the claim's own identification (its class names it theory)" : null, ruled, pureIdentification },
    evidence, experiments,
  };
}
const n2 = (x) => (x && !x.missing ? JSON.stringify(x) : null);
function readSealed(m, cfg) {
  // sealed.tsv rows give only when a plan was first on record and its commit; no sealed record is opened
  const out = new Map();
  for (const f of m._g.fields || []) {
    const p = path.join(f.dir || "", cfg.sealed_rows || "sealed.tsv");
    if (!f.dir || !fs.existsSync(p)) continue;
    const [h, ...rows] = fs.readFileSync(p, "utf8").trim().split("\n");
    const ks = h.split("\t");
    for (const r of rows) { const v = r.split("\t"); const o = Object.fromEntries(ks.map((k, i) => [k, v[i]])); if (o.experiment) out.set(o.experiment, o); }
  }
  return out;
}

export function renderDrill(D, level) {
  const L = [], c = D.claim;
  const lv = LEVELS.indexOf(level);
  L.push(`CLAIM ${c.id}${c.line ? ` (steelman line ${c.line})` : ""}`, `  ${cut(c.says, 160)}`);
  L.push(`  class: ${c.class || "not evaluated"}; ${c.load_bearing == null ? "" : c.load_bearing ? "load-bearing; " : "not load-bearing; "}the plan's tie: ${c.verdict || "none"}; tasks that discharge it: ${c.tasks.join(", ") || "none named"}`);
  if (c.mismatch) L.push(`  the evaluation: ${cut(c.mismatch, 150)}`);
  L.push(`  against, at any level below: ${c.against.length ? c.against.slice(0, 4).map((x) => cut(x, 70)).join("; ") + (c.against.length > 4 ? ` (+${c.against.length - 4})` : "") : "nothing on record"}`);
  if (c.siblings.length) L.push(`  the same line also gives: ${c.siblings.join(", ")}`);
  if (lv < 1) { L.push(`  > --down proof`); return L; }
  const p = D.proof;
  L.push("", "PROOF");
  if (!p.theorems.length) L.push("  no Lean theorem is named for it in its grounds or its evaluation");
  for (const t of p.theorems) { L.push(`  ${t.theorem} at ${t.at || "not found in the tree"}${t.conjuncts ? ` (${t.conjuncts.count} conjuncts, ${t.conjuncts.statedElsewhere} also stated in other theorems)` : ""}`);
    if (t.inputs.length) L.push(`    takes: ${t.inputs.map((b) => `${b.names} : ${cut(b.type, 40)} [${b.kind}${b.fields ? `, ${b.fields} fields at ${b.structAt}` : ""}]`).join("; ")}`); for (const x of t.corollaries.slice(0, 4)) L.push(`    folded: ${x}`); if (t.corollaries.length > 4) L.push(`    (+${t.corollaries.length - 4} more folded)`); }
  if (p.duplicates) L.push(`  duplicates read from ${p.duplicates}`);
  const byKind = {}; for (const x of p.inputs) (byKind[x.lean ? x.strength : "measured (a record it rests on)"] ||= []).push(x.lean ? x.record.split(" (")[0] : `${x.record} [${x.strength}]`);
  L.push(`  unproved inputs: ${Object.entries(byKind).map(([k, v]) => `${k}: ${v.join("; ")}`).join(" | ") || "none"}${p.identification ? ` | identification: ${p.identification}` : ""}${p.ruled.length ? ` | ruled, named in the evaluation: ${p.ruled.join(", ")}` : ""}`);
  if (p.pureIdentification) { L.push("  A pure identification: it rests on no theorem and no measured input. The disclosure stops here."); return L; }
  if (lv < 2) { L.push(`  > --down evidence`); return L; }
  L.push("", "EVIDENCE (per measured input: its exact and near clusters, its rules; met is at most)");
  for (const e of D.evidence) {
    if (e.lean) { L.push(`  ${e.record}: a Lean structure; its fields are read at their own claims`); continue; }
    if (e.missing) { L.push(`  ${e.record}: not in a store here`); continue; }
    const cs = e.comparisons;
    L.push(`  ${e.record}: exact ${e.exact.id} (${e.exact.members}, ${e.exact.evidence} evidence), near ${e.near.id} (${e.near.members} statements, ${e.near.experiments.length} experiments, ${e.near.evidence} pieces of evidence)`);
    L.push(`    near formed by: ${e.near.how.join("; ") || "one exact cluster"}`);
    L.push(`    rules: ${cs.filter((x) => x.sealed === "before").length} sealed before, ${cs.filter((x) => x.sealed === "after").length} after; ${cs.filter((x) => x.match === "met").length} met at most, ${cs.filter((x) => x.match === "missed").length} missed`);
    for (const x of cs.slice(0, 4)) L.push(`      ${x.sealed}/${x.match}: ${cut(x.clause, 70)}${x.verdict ? ` (${cut(x.verdict, 30)})` : ""}`);
    if (Object.keys(e.near.conditions).length) L.push(`    conditions: ${Object.entries(e.near.conditions).map(([k, v]) => `${k} ${v.slice(0, 5).join(", ")}${v.length > 5 ? "…" : ""}`).join("; ")}`);
    if (e.near.disagree.length) L.push(`    disagree: ${e.near.disagree.slice(0, 3).join("; ")}`);
  }
  if (lv < 3) { L.push(`  > --down experiments`); return L; }
  L.push("", "EXPERIMENTS");
  for (const x of D.experiments) {
    if (x.missing) { L.push(`  ${x.id}: ${x.missing}`); continue; }
    L.push(`  ${x.id}: ${cut(x.asked, 80)}`);
    L.push(`    stake ${x.stake ? `${x.stake.plan} ${String(x.stake.sha256).slice(0, 12)}, first on record ${x.stake.first_on_record}${x.stake.before_the_report ? ", before the report" : ""}` : "none on record"}${x.freeze ? `; frozen at ${x.freeze.plan_commit.slice(0, 8)}` : ""}`);
    L.push(`    amendments: ${x.amendments.length ? x.amendments.map((a) => `${path.basename(a.plan)} (${a.first_on_record.slice(0, 10)})`).join(", ") : "none"}`);
    const r = x.comparisons;
    L.push(`    report ${x.report} ${String(x.report_sha256).slice(0, 12)}; ${r.statements} statements, rules ${r.before} sealed before and ${r.after} after, ${r.met} met at most, ${r.missed} missed; runs ${r.finished} of ${r.planned} planned`);
    L.push(`    kept files: ${x.kept.count}${x.kept.count ? `, ${x.kept.checked} checked against the tree: ${Object.entries(x.kept.states).map(([k, v]) => `${v} ${k}`).join(", ")}` : ""}`);
    L.push(`    run again: ${x.runAgain.join("; ")}`);
  }
  return L;
}
