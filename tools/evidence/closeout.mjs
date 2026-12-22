// A milestone's close-out that is not a stake (config closeouts: milestone, dir, page): what its standing page and the
// logs under its folder say, by pattern. The replay counts come from the page; III-rate's state from a CI log line
// "III-rate (<build>): REPRODUCED" or "NOT REPRODUCED" in any file under the folder, else from the page's own words.
import fs from "node:fs";
import path from "node:path";

export const CLOSEOUT_RULE = "a close-out is not a stake and is never RUN or MET: its line gives the standing page's 'N manifest lines, M run twice' and 'All K reruns equal', and each 'III-rate (<build>): REPRODUCED | NOT REPRODUCED' line found in a file under its folder; with none, the page's 'NOT REPRODUCED on <platform>' and that no CI result is recorded there";

function files(dir, out = []) { if (!fs.existsSync(dir)) return out; for (const f of fs.readdirSync(dir, { withFileTypes: true })) { const p = path.join(dir, f.name); if (f.isDirectory()) files(p, out); else if (/\.(md|txt|log|tsv)$/.test(f.name) && fs.statSync(p).size < 4e6) out.push(p); } return out; }

export function readCloseout(trees, c) {
  const t = trees.find((x) => fs.existsSync(path.join(x.dir, c.dir, c.page)));
  if (!t) return { ...c, missing: `no ${path.join(c.dir, c.page)} in a tree given` };
  const page = fs.readFileSync(path.join(t.dir, c.dir, c.page), "utf8").replace(/\*\*?|`/g, "").replace(/\s+/g, " ");
  const m1 = /(\d+) manifest lines, (\d+) run twice/.exec(page), m2 = /All (\d+) reruns equal/.exec(page);
  const ci = new Map();
  for (const f of files(path.join(t.dir, c.dir))) for (const m of fs.readFileSync(f, "utf8").matchAll(/III-rate \(([\w-]+)\): (NOT REPRODUCED|REPRODUCED)[^\n]*/g)) ci.set(m[1], { state: m[2], file: path.relative(t.dir, f) });
  const local = /III-rate (?:is )?NOT REPRODUCED on ([\w -]+?)(?: \(|[.:,])/i.exec(page);
  return { ...c, tree: t.label, manifest: m1 ? Number(m1[1]) : null, twice: m1 ? Number(m1[2]) : null, equal: m2 ? Number(m2[1]) : null,
    ci: [...ci].map(([build, x]) => ({ build, ...x })), local: local ? local[1].trim() : null };
}

export function closeoutLine(x) {
  if (x.missing) return `close-out (${x.milestone}): ${x.missing}`;
  const iii = x.ci.length ? x.ci.map((c) => `III-rate (${c.build}) ${c.state === "REPRODUCED" ? "reproduced" : "not reproduced"} on Linux CI (${c.file})`).join("; ")
    : `III-rate not reproduced on ${x.local || "this machine"}; no CI result recorded under ${x.dir}/`;
  return `close-out replay (${path.join(x.dir, x.page)}, ${x.tree}; not a stake): ${x.manifest ?? "?"} manifest lines, ${x.equal ?? x.twice ?? "?"} rerun equal; ${iii}`;
}
