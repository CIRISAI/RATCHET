// --milestones: for each publication milestone, counts and names only, from the plan, the re-evaluation record, the
// claims ledger and the runs read from every tree given (runs.mjs): tasks, run, met, startable now (every requirement
// met or run), blocked and by what, ledger rows by standing, and the next three tasks on the critical chain to it.
import { STATUSES, exitOf } from "./goals.mjs";
import { renderTaskRuns, RUN_RULES } from "./runs.mjs";
import { layers, chains } from "./path.mjs";
import { closeoutLine, CLOSEOUT_RULE } from "./closeout.mjs";
import { MET_RULES } from "./met.mjs";

export const MILESTONE_RULES = {
  tasks: "the tasks the plan's milestone table adds at the milestone, as the path reads them (lettered parts and per-result parts included)",
  met: "the re-evaluation record (or the plan row) says met or done, or MET by met.mjs",
  get run() { return RUN_RULES.run; },
  startable: "not met, not run, and every requirement met or run (a per-result check starts on what exists)",
  blocked: "not met, not run, not startable: the requirements that are neither met nor run",
  chain: "the critical chain to the milestone: the longest chain of requirements ending at a task of the milestone (its tasks and the earlier milestones', less a part that needs a later milestone's task, as the path's 'reaches past'), in order; the first three tasks on it neither met nor run",
};

// G from buildGoals (with runs), v the path to the last milestone
export function chainTo(v, id) {
  const P = v.plan, pm = P.milestones.find((x) => x.id === id), vm = v.milestones.find((x) => x.id === id);
  if (!pm || !vm || vm.shownOnly) return [];
  const past = new Set((vm.past || []).map((x) => x.split(" ")[0]));
  const targets = pm.cumulative.filter((t) => !past.has(t) && P.node.has(t));
  const Ly = layers(P, targets);
  const ends = targets.filter((t) => Ly.layer.get(t) === Ly.n);
  return chains(P, Ly, ends)[0] || [];
}
export function buildMilestones({ G, v }) {
  const R = G._runs;
  const byId = new Map(v.all.map((t) => [t.id, t]));
  const met = (id) => /^(met|done)\b/.test((byId.get(id) || { standing: { words: "" } }).standing.words);
  const run = (id) => !!(R && R.isRun(id));
  const done = (id) => met(id) || run(id);
  return G.milestones.filter((ms) => { const vm = v.milestones.find((x) => x.id === ms.id); return vm && !vm.shownOnly; }).map((ms) => {
    const own = ms.own;
    const startable = own.filter((id) => !done(id) && (byId.get(id).perResult || byId.get(id).requires.every(done)));
    const blocked = own.filter((id) => !done(id) && !startable.includes(id)).map((id) => ({ id, by: byId.get(id).requires.filter((r) => !done(r)) }));
    const chain = chainTo(v, ms.id);
    return { id: ms.id, title: ms.title, papers: ms.papers, tasks: own, run: own.filter(run), met: own.filter(met), startable, blocked, ledger: ms.ledger,
      chain, next: chain.filter((id) => !done(id)).slice(0, 3) };
  });
}

export function renderMilestones(M, { G, v, trees, planLine }) {
  const R = G._runs;
  const L = [`MILESTONES, by code. ${planLine}`, `Trees read for runs: ${trees.map((t) => `${t.label} = ${t.dir}${t.commit ? ` at ${t.commit}` : ""}`).join("; ")}. Lean and the ledger from ${trees[0].label}.`, "RULES:"];
  for (const [k, x] of Object.entries(MILESTONE_RULES)) L.push(`  ${k}: ${x}`);
  for (const [k, x] of Object.entries(RUN_RULES)) if (k !== "run") L.push(`  ${k}: ${x}`);
  for (const [k, x] of Object.entries(MET_RULES)) L.push(`  ${k === "met" ? "MET" : `met.${k}`}: ${x}`);
  L.push(`  close-out: ${CLOSEOUT_RULE}`);
  L.push("", "milestone | tasks | run | met | startable now | blocked | ledger rows (" + STATUSES.join(", ") + ") | next three on the critical chain");
  for (const m of M) L.push(`${m.id} | ${m.tasks.length} | ${m.run.length} | ${m.met.length} | ${m.startable.length} | ${m.blocked.length} | ${m.ledger.rows}: ${STATUSES.map((s) => m.ledger[s]).join(", ")} | ${m.next.join(", ") || "none"}`);
  for (const m of M) {
    L.push("", `${m.id} ${m.title} [${m.papers.join(", ") || "no paper"}]`);
    L.push(`  tasks (${m.tasks.length}): ${m.tasks.join(", ")}`);
    L.push(`  run (${m.run.length}): ${m.run.join(", ") || "none"}`);
    L.push(`  met (${m.met.length}): ${m.met.join(", ") || "none"}`);
    L.push(`  startable now (${m.startable.length}): ${m.startable.join(", ") || "none"}`);
    L.push(`  blocked (${m.blocked.length}): ${m.blocked.map((b) => `${b.id} by ${b.by.join(", ")}`).join("; ") || "none"}`);
    for (const c of (R && R.closeouts || []).filter((x) => x.milestone === m.id)) L.push(`  ${closeoutLine(c)}`);
    L.push(`  ledger rows (${m.ledger.rows}): ${STATUSES.map((s) => `${s} ${m.ledger[s]}`).join(", ")}`);
    L.push(`  critical chain to ${m.id} (${m.chain.length}): ${m.chain.join(" → ") || "none"}; next three neither met nor run: ${m.next.join(", ") || "none"}`);
    const withRuns = m.tasks.filter((id) => R && R.byTask.has(id));
    if (withRuns.length) { L.push("  stakes with results:"); for (const id of withRuns) L.push(...renderTaskRuns(id, R, { exit: exitOf(v, id), indent: "    " })); }
  }
  // runs tied to a task outside every milestone on this path
  const inMs = new Set(M.flatMap((m) => m.tasks));
  const outside = R ? [...R.byTask.keys()].filter((id) => !inMs.has(id)).sort() : [];
  if (outside.length) { L.push("", `STAKES WITH RESULTS FOR TASKS IN NO MILESTONE HERE: ${outside.join(", ")}`); for (const id of outside) L.push(...renderTaskRuns(id, R, { exit: exitOf(v, id), indent: "  " })); }
  return L;
}
