// The short chain's page, as the page groups it (proved with no input; identified; read; ruled), set beside the legs
// of the graph that cite each link's theorems. Read from the tree given; nothing is judged.
import fs from "node:fs";
import path from "node:path";

const uniq = (a) => [...new Set(a)];
const tick = (s) => uniq([...String(s).matchAll(/`([^`]+)`/g)].map((m) => m[1]).filter((x) => /^[A-Za-z_][\w.']*$/.test(x) && /[a-z]/.test(x)));

export function parsePage2(text) {
  const lines = text.split("\n");
  const sec = (re) => { const i = lines.findIndex((l) => re.test(l)); if (i < 0) return []; const j = lines.slice(i + 1).findIndex((l) => /^## /.test(l)); return lines.slice(i + 1, j < 0 ? undefined : i + 1 + j); };
  const proved = [];
  let cur = null;
  for (const l of sec(/^## 1\./)) {
    const m = /^(\d+)\.\s+(.*)/.exec(l);
    if (m) { cur = { n: Number(m[1]), text: m[2], group: "proved" }; proved.push(cur); }
    else if (cur && /^\s+\S/.test(l)) cur.text += " " + l.trim();
    else if (/^\*\*Taken out/.test(l)) cur = null;
  }
  for (const p of proved) { p.theorems = tick(p.text); p.text = p.text.replace(/\s*\*\*proved\*\*\s*$/, ""); }
  const identified = [];
  for (const l of sec(/^## 2\./)) {
    const c = l.split("|").map((x) => x.trim());
    if (c.length < 6 || /^-+$/.test(c[1]) || c[1] === "field") continue;
    identified.push({ field: c[1].replace(/`/g, ""), reading: c[2], test: c[3], gantt: c[4], tasks: uniq((c[4].match(/\b[A-Z]\d+[a-z]?\b/g) || []).filter((x) => !/^M\d/.test(x))), group: "identified" });
  }
  const readT = sec(/^## 3\./).join("\n");
  const read = readT ? [{ text: (/\*\*([^*]+)\*\*/.exec(readT) || [])[1] || "the read", theorems: tick(readT).filter((x) => /^[A-Z]\w*\./.test(x)), group: "read" }] : [];
  const ruled = sec(/^## 4\./).filter((l) => /^- \*\*/.test(l)).map((l) => ({ text: (/^- \*\*([^*]+)\*\*/.exec(l) || [])[1], theorems: tick(l), group: "ruled" }));
  return { proved, identified, read, ruled };
}

// the chain's Lean file: each conjunct of the core Prop beside the proof term that discharges it, and the theorems that
// term cites; the identifications' fields with the names their doc comments cite and the steelman lines they name
const splitTop = (s, sep) => { const out = []; let d = 0, cur = ""; for (let i = 0; i < s.length; i++) { const c = s[i]; if ("([{⟨".includes(c)) d++; else if (")]}⟩".includes(c)) d--; if (d === 0 && s.startsWith(sep, i)) { out.push(cur); cur = ""; i += sep.length - 1; continue; } cur += c; } out.push(cur); return out.map((x) => x.trim()).filter(Boolean); };
const stripComments = (s) => s.replace(/\/-[\s\S]*?-\//g, " ").replace(/--[^\n]*/g, " ");
export function parseLean2(text, open = []) {
  const body = (name, kind) => { const i = text.search(new RegExp(`^${kind}\\s+${name}\\b`, "m")); if (i < 0) return null; const j = text.slice(i + 1).search(/^(theorem|def|structure|lemma|\/--|\/-!|end)\b/m); return text.slice(i, j < 0 ? undefined : i + 1 + j); };
  const prop = body("CoreProp", "def"), core = body("chain_core", "theorem");
  const conj = prop ? splitTop(stripComments(prop.slice(prop.indexOf(":=") + 2)), "∧") : [];
  const aliases = new Map();
  if (core) {
    for (const m of core.matchAll(/obtain\s+⟨([^⟩]*)⟩\s*:=\s*([\w.']+)/g)) for (const a of m[1].split(",").map((x) => x.trim()).filter((x) => x && x !== "_")) aliases.set(a, m[2]);
    for (const m of core.matchAll(/have\s+(\w+)\s*:=\s*([\w.']+)/g)) aliases.set(m[1], m[2]);
  }
  let terms = [];
  if (core) { const k = core.lastIndexOf("exact ⟨"); if (k >= 0) { let d = 0, e = k + 6; for (; e < core.length; e++) { if (core[e] === "⟨") d++; else if (core[e] === "⟩") { d--; if (d === 0) break; } } terms = splitTop(core.slice(k + 7, e), ","); } }
  const cites = (t) => uniq([...t.matchAll(/(?<![\w.'])([A-Za-z_][\w']*(?:\.[A-Za-z_][\w']*)*)/g)].map((m) => m[1]).filter((x) => !/^(by|intro|exact|fun|_|h\d*|hg|hB|hx|hD|h0|h1|h2|r|t|n|k|E|P|Q|T|S|M|L|Y|gy|gx|u|v|X|Hu|Hd|a|b|f|B|x|D|g|W|R|z|lam|q₁|q₂|q₃|j|k₁|k₂|k₃|m₁|m₂|m₃)$/.test(x) && !/^\d/.test(x)).map((x) => aliases.get(x.split(".")[0]) && !x.includes(".") ? aliases.get(x) : x).map((x) => x.replace(/\.\d+(\.\d+)*$/, "").replace(/\.(1|2)$/, "")));
  const conjuncts = conj.map((c, i) => ({ i: i + 1, prop: c.replace(/\s+/g, " ").slice(0, 120), head: (/^\(?\s*([A-Za-z_][\w.']*)/.exec(c) || [])[1] || null, proof: terms[i] ? cites(terms[i]) : [] }));
  const ids = [];
  const st = body("Identifications", "structure");
  if (st) for (const m of st.matchAll(/\/--([\s\S]*?)-\/\s*(\w+)\s*:\s*Prop/g)) ids.push({ field: m[2], doc: m[1].replace(/\s+/g, " ").trim(), cites: tick(m[1]), line: Number((/STEELMAN line (\d+)/.exec(m[1]) || [])[1]) || null, tasks: uniq((m[1].match(/\b[A-G]\d+[a-z]?\b/g) || [])) });
  // a Prop named in a conjunct's head resolves to the theorems its proof term cites
  const propTo = new Map(); for (const c of conjuncts) if (c.head && /^[A-Z]/.test(c.head) && !c.head.includes(".")) propTo.set(c.head, c.proof);
  const resolve = (names) => uniq(names.flatMap((n) => propTo.get(n) || [n]));
  for (const x of ids) x.theorems = resolve(x.cites);
  return { conjuncts, ids, resolve, propTo };
}

export function loadPage2(tree, cfg = {}) {
  const page = path.join(tree, cfg.page || "conformance/unify/END_TO_END_SHORT_2.md");
  const lean = path.join(tree, cfg.lean || "lean/CIRISHolon/ShortChain2.lean");
  if (!fs.existsSync(page)) return null;
  const P = parsePage2(fs.readFileSync(page, "utf8"));
  const L = fs.existsSync(lean) ? parseLean2(fs.readFileSync(lean, "utf8")) : null;
  if (L) {
    // the page's names resolved through the Lean file: a Prop to the theorems that prove it
    for (const l of [...P.proved, ...P.read, ...P.ruled]) l.theorems = L.resolve(l.theorems);
    for (const r of P.identified) { const x = L.ids.find((y) => y.field === r.field); if (x) { r.theorems = x.theorems; r.line = x.line; r.leanTasks = x.tasks; } }
  }
  return { page: path.relative(tree, page), lean: fs.existsSync(lean) ? path.relative(tree, lean) : null, leanParse: L ? { conjuncts: L.conjuncts.length, ids: L.ids.length, mapped: [...L.propTo].map(([k, v]) => `${k} -> ${v.join(", ")}`) } : null, ...P };
}

// an identification row for a leg: the field's words (is/are/the dropped) are the claim id's last segment's words;
// else the row's tasks meet the leg's and every word of the claim's segment is in the field; else the one row sharing a
// long word
const words = (s) => String(s).replace(/([a-z])([A-Z])/g, "$1_$2").toLowerCase().split(/[_\W]+/).filter((w) => w && !["is", "are", "the", "a", "of"].includes(w));
export function identificationOf(page, leg) {
  if (!page) return null;
  // from the Lean file: the steelman line its doc names, then a theorem its doc cites (resolved through the Props)
  if (page.leanParse) {
    const byLine = page.identified.find((r) => r.line && leg.line === r.line);
    if (byLine) return byLine;
    const byThm = page.identified.find((r) => (r.theorems || []).some((t) => (leg.theorems || []).some((x) => sameThm(t, x))));
    if (byThm) return byThm;
    return null; // with the Lean file read, no matching by names
  }
  const seg = words(leg.claim.split(".").pop());
  const eq = page.identified.find((r) => { const f = words(r.field); return f.length === seg.length && f.every((w, i) => w === seg[i]); });
  if (eq) return eq;
  const sub = page.identified.find((r) => r.tasks.some((t) => leg.tasks.includes(t)) && seg.length && seg.every((w) => words(r.field).includes(w)));
  if (sub) return sub;
  // else the one row that shares a long word (six letters or more) with the claim's segment
  const long = seg.filter((w) => w.length >= 6);
  const hits = page.identified.filter((r) => words(r.field).some((w) => long.includes(w)));
  return hits.length === 1 ? hits[0] : null;
}

// a theorem name on the page matches a leg's theorem when the full name is equal or one ends with the other's ".name"
function sameThm(a, b) { return a === b || a.endsWith(`.${b}`) || b.endsWith(`.${a}`) || a.split(".").pop() === b.split(".").pop() && (a.includes(".") !== b.includes(".") || a.split(".")[0] === b.split(".")[0]); }

export function compareChain(page, W) {
  const links = [...page.proved, ...page.read, ...page.ruled].map((l) => ({ ...l, legs: W.legs.filter((g) => (g.theorems || []).some((t) => l.theorems.some((x) => sameThm(t, x)))).map((g) => ({ claim: g.claim, colour: g.colour, identified: g.identified })) }));
  const ids = page.identified.map((r) => ({ ...r, legs: W.legs.filter((g) => (g.identified || g.colour === "grey") && identificationOf(page, g) === r).map((g) => ({ claim: g.claim, colour: g.colour, identified: g.identified })) }));
  const cited = new Set(links.flatMap((l) => l.legs.map((g) => g.claim)));
  const greenNoLink = W.legs.filter((g) => /green/.test(g.colour) && !cited.has(g.claim)).map((g) => ({ claim: g.claim, colour: g.colour, theorems: g.theorems }));
  return { page: page.page, lean: page.lean, links, identified: ids, noLeg: links.filter((l) => !l.legs.length).map((l) => `${l.group} ${l.n || ""} ${l.text.slice(0, 60)}`.replace(/\s+/g, " ")), greenNoLink };
}

export function renderChain2(R) {
  const L = [];
  L.push(`SHORT CHAIN 2 as ${R.page} groups it${R.lean ? `, beside ${R.lean}` : ""}; per link, the graph's legs that cite its theorems.`);
  const leg = (g) => `${g.claim.replace(/^steelman\./, "")} ${g.colour}${g.identified ? " [id]" : ""}`;
  for (const grp of ["proved", "read", "ruled"]) {
    const ls = R.links.filter((l) => l.group === grp);
    if (!ls.length) continue;
    L.push("", `${grp.toUpperCase()}${grp === "proved" ? ", WITH NO INPUT" : ""} (${ls.length})`);
    for (const l of ls) L.push(`  ${l.n ? `${l.n}. ` : ""}${l.text.slice(0, 70)}${l.text.length > 70 ? "…" : ""} | ${l.theorems.slice(0, 3).join(", ")}${l.theorems.length > 3 ? " …" : ""} | legs: ${l.legs.length ? l.legs.map(leg).join("; ") : "none"}`);
  }
  L.push("", `IDENTIFIED (${R.identified.length}): field | what would test it | GANTT | legs`);
  for (const r of R.identified) L.push(`  ${r.field} | ${r.test.slice(0, 60)} | ${r.gantt} | ${r.legs.length ? r.legs.map(leg).join("; ") : "no leg matched"}`);
  L.push("", `Links with no leg (${R.noLeg.length}): ${R.noLeg.join("; ") || "none"}`);
  L.push(`Green legs with no link (${R.greenNoLink.length}): ${R.greenNoLink.map((g) => `${g.claim.replace(/^steelman\./, "")} (${(g.theorems || []).slice(0, 2).join(", ")})`).join("; ") || "none"}`);
  return L;
}
