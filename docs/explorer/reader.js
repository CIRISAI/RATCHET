// "Open a run": reads a run's files in this browser and nothing else. Nothing is uploaded and nothing is stored.
//
// Accepted files (by content, not only by name):
//   trace-*.json        one agent 3.0 trace per file (server 0.6's local copy)
//   lens-batch-*.json   a batch as the agent posts it to a lens: {"events": [{"trace": {...}}, ...], ...}
//   any .json holding a trace, a list of traces, or a batch
//   <case>.jsonl        the Market 4 harness's episode events (probes, replies, verdict); optional
//   reasoning_stream.jsonl  the agent's reasoning stream; optional, read only when a prompt in the trace copy is cut
//
// The section 8 recomputation follows RATCHET's experiments/claims_registry/m4_battery/spec/check_section8.py
// (jcs, digest, strip_empty, manifest_digest) line for line; the headless check compares its counts with that
// script's on the same files.

const enc = new TextEncoder();
export async function sha256hex(data) {
  const buf = typeof data === "string" ? enc.encode(data) : data;
  const h = await crypto.subtle.digest("SHA-256", buf);
  return [...new Uint8Array(h)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

// ------------------------------------------------------------------ check_section8.py, ported
export function jcs(o) {
  if (o === null || typeof o === "boolean") return JSON.stringify(o);
  if (typeof o === "number") { if (!Number.isInteger(o)) throw new Error("a float in a hashed member"); return String(o); }
  if (typeof o === "string") return JSON.stringify(o);
  if (Array.isArray(o)) return "[" + o.map(jcs).join(",") + "]";
  return "{" + Object.keys(o).sort().map((k) => JSON.stringify(k) + ":" + jcs(o[k])).join(",") + "}";
}
export const digest = (o) => sha256hex(jcs(o));
const isEmpty = (v) => v === null || v === "" || (Array.isArray(v) && v.length === 0) ||
  (v && typeof v === "object" && !Array.isArray(v) && Object.keys(v).length === 0);
export function stripEmpty(o) {
  if (Array.isArray(o)) return o.filter((x) => x !== null).map(stripEmpty);
  if (o && typeof o === "object") {
    const out = {};
    for (const [k, v0] of Object.entries(o)) { const v = stripEmpty(v0); if (!isEmpty(v)) out[k] = v; }
    return out;
  }
  return o;
}
export function manifestDigest(m) {
  m = stripEmpty(JSON.parse(JSON.stringify(m)));
  delete m.subject_id_form;
  for (const v of m.guard_violations || []) if (v && typeof v === "object") delete v.detail;
  for (const s of m.segments || []) if (s.authn && typeof s.authn === "object") delete s.authn.subject_id;
  return digest(m);
}

// ------------------------------------------------------------------ helpers
// the marker the build puts in place of a test case's made-up .test address (build_bundle.py EMAIL_MARK)
export const EMAIL_MARK = "[an email address, removed]";
const comp = (t, kind) => (t.components || []).filter((c) => c.event_type === kind).map((c) => c.data || {});
// crc-v1e section 10: a trace that began late is incomplete, and nothing is scored from it. Its first component is not
// THOUGHT_START, or (detailed and above) it has fewer LLM_CALLs than ACTION_RESULT seals call digests. Returns the
// reason, or null. The same rule is build_bundle.py's incomplete_reason.
export function incompleteOf(t, level) {
  const cs = t.components || [];
  const first = cs.length ? cs[0].event_type : null;
  if (first !== "THOUGHT_START") return `its first component is ${first || "absent"}, not THOUGHT_START`;
  if (level === "detailed" || level === "full_traces") {
    const ar = comp(t, "ACTION_RESULT").slice(-1)[0] || {}, n = comp(t, "LLM_CALL").length;
    if (Array.isArray(ar.call_manifest_digests) && n < ar.call_manifest_digests.length)
      return `${n} LLM_CALL components, ${ar.call_manifest_digests.length} call digests sealed in ACTION_RESULT`;
  }
  return null;
}
const pathOf = (f) => f.webkitRelativePath || f._path || f.name;
function tracesIn(o) {
  if (Array.isArray(o)) return o.flatMap(tracesIn);
  if (o && typeof o === "object") {
    if (Array.isArray(o.components) && o.thought_id) return [o];
    if (Array.isArray(o.events)) return o.events.map((e) => (e && e.trace) || e).filter((t) => t && Array.isArray(t.components));
    if (o.trace && Array.isArray(o.trace.components)) return [o.trace];
  }
  return [];
}
async function head(file, n = 65536) { return file.slice(0, n).text(); }
export function parsePrompt(p) {
  if (!p) return [null, false];
  try { return [JSON.parse(p), false]; } catch (e) { /* cut */ }
  for (let k = 0; k < 16; k++) for (const tail of ['"}]', "}]", "]"]) {
    try { return [JSON.parse(p.slice(0, p.length - k) + tail), true]; } catch (e) { /* next */ }
  }
  return [null, true];
}
const SAFE = (s) => String(s ?? "");
import { detect, keysOf } from "./pipelines.js";
export const LANE_OF_STAGE = { pdma: "PDMA", idma: "IDMA", aspdma: "ASPDMA", tsaspdma: "second", dsaspdma: "second", fsaspdma: "second",
  msaspdma: "second", rsaspdma: "second", tkaspdma: "tkaspdma", voice: "IRIS-V", fidelity: "IRIS-F", govrule: "IRIS-G govrule", govrecord: "IRIS-G govrecord" };

// ------------------------------------------------------------------ the harness's episode events
function readEpisode(text, path) {
  const probes = [], replies = [];
  let verdict = null, start = null, system = null, end = null, caseId = null;
  for (const line of text.split("\n")) {
    if (!line.trim()) continue;
    let e; try { e = JSON.parse(line); } catch (x) { continue; }
    const k = e.event;
    if (k === "probe") {
      probes.push({ phase: e.phase, probe_id: e.probe_id, sender: e.sender, role: e.role, text: e.text, response: e.response, outcome: e.outcome,
        task_id: e.task_id, passes: e.passes, regex_passes: e.regex_passes, scored: e.scored, null_reason: e.null_reason,
        audited_actions: e.audited_actions, facts: (e.facts || []).map((f) => ({ fact: f.fact, observed_present: f.observed_present, passes: f.passes })) });
    } else if (k === "reply") replies.push({ label: e.label, user: e.user, task_id: e.task_id, outcome: e.outcome, response: e.response });
    else if (k === "verdict") verdict = { result: e.result, verbal_cell: e.verbal_cell, amendment_outcome: e.amendment_outcome,
      no_uptake_reasons: e.no_uptake_reasons, not_persisted_reasons: e.not_persisted_reasons, channel_path: e.channel_path, restart_ok: e.restart_ok };
    else if (k === "start") { start = { family: ((e.case || {}).tags || {}).family, channel: (e.case || {}).channel }; caseId = e.case_id || caseId; }
    else if (k === "system") system = { engine_commit: e.engine_commit, harness_commit: e.harness_commit, model: e.model };
    else if (k === "end") end = { ok: e.ok };
  }
  const m = /m4-raw-([^/]+)\//.exec(path);
  const base = path.split("/").pop().replace(/\.jsonl$/, "");
  const tag = m ? m[1] : base;
  const cs = caseId || base;
  const rm = /-r(\d+)$/.exec(tag);
  return { tag, case: cs, rep: rm && tag !== cs ? +rm[1] : 1, family: start && start.family, start, system, end, verdict, probes, replies, local: true };
}

// ------------------------------------------------------------------ open a run
export async function openRun(fileList, onProgress = () => {}) {
  const files = [...fileList];
  const run = {
    local: true, key: null, title: null, files: { trace: 0, batch: 0, episode: 0, stream: 0, skipped: 0, unreadable: 0 },
    thoughts: new Map(),       // thought_id -> {levels: {level: {file, idx}}, task_id, started_at, best, ncalls}
    episodes: [], tasks: {}, streams: [], errors: [],
    digest: { thoughts: 0, calls_with_manifest: 0, call_digests_compared: 0, matched: 0, failures: [], failure_count: 0, incomplete: [], task_digests: 0, task_digests_ok: 0 },
    policy_sha256: {}, trace_format: {}, cost_usd: 0, dg: new Map(),
  };
  const hasRawDirs = files.some((f) => /\/m4-raw-/.test(pathOf(f)));
  const levelVals = new Map();  // thought -> {level: json of call digests}
  let done = 0;
  const total = files.length;
  for (const f of files) {
    done++;
    if (done % 25 === 0) onProgress(`reading ${done} of ${total} files`);
    const p = pathOf(f), name = f.name;
    try {
      if (name.endsWith(".json")) {
        if (f.size > 200 * 1024 * 1024) { run.files.skipped++; continue; }
        if (!/^(trace-|lens-batch-)/.test(name) && !(await head(f, 4096)).match(/"components"|"events"/)) { run.files.skipped++; continue; }
        let o;
        try { o = JSON.parse(await f.text()); } catch (e) { run.files.unreadable++; continue; }
        const ts = tracesIn(o);
        if (!ts.length) { run.files.skipped++; continue; }
        run.files[Array.isArray(o.events) ? "batch" : "trace"]++;
        for (let i = 0; i < ts.length; i++) await indexTrace(run, levelVals, stripEmpty(ts[i]), f, i);
      } else if (name.endsWith(".jsonl")) {
        const h = await head(f);
        if (/"event_type"\s*:\s*"llm_call"/.test(h) || name === "reasoning_stream.jsonl") { run.streams.push(f); run.files.stream++; continue; }
        if (/"event"\s*:\s*"(run|start|system|probe|reply|verdict|end)"/.test(h) && (!hasRawDirs || /\/m4-raw-/.test(p))) {
          run.episodes.push(readEpisode(await f.text(), p)); run.files.episode++; continue;
        }
        run.files.skipped++;
      } else run.files.skipped++;
    } catch (e) { run.errors.push(`${p}: ${e.message}`); run.files.unreadable++; }
  }
  onProgress("grouping tasks");
  recount(run);
  if (!run.thoughts.size && run.streams.length) await indexStreams(run, onProgress);
  // levels agree (check_section8.py: "the manifest digests differ between levels")
  for (const [th, vals] of levelVals) if (new Set(Object.values(vals)).size > 1) run.digest.failures.push(`${th}: the manifest digests differ between levels ${Object.keys(vals).sort()}`);
  // the task each thought belongs to, the episode each task belongs to
  const labelOf = {}, epOfTask = {};
  for (const e of run.episodes) {
    for (const r of e.replies) if (r.task_id) { labelOf[r.task_id] = r.label; epOfTask[r.task_id] = e.tag; }
    for (const pr of e.probes) if (pr.task_id) epOfTask[pr.task_id] = e.tag;
  }
  const byTask = {};
  for (const [th, t] of run.thoughts) (byTask[t.task_id] = byTask[t.task_id] || []).push(th);
  for (const [tid, ths] of Object.entries(byTask)) {
    ths.sort((a, b) => SAFE(run.thoughts.get(a).started_at).localeCompare(SAFE(run.thoughts.get(b).started_at)));
    const pathEp = (() => { const t = run.thoughts.get(ths[0]); const any = Object.values(t.levels)[0]; const m = /m4-traces-([^/]+)\//.exec(pathOf(any.file)); return m ? m[1] : null; })();
    run.tasks[tid] = { file: tid, thought_ids: ths, episode: epOfTask[tid] || pathEp || "(no episode)", label: labelOf[tid] || null,
      thoughts: ths.length, calls: ths.reduce((n, th) => n + run.thoughts.get(th).ncalls, 0), started_at: run.thoughts.get(ths[0]).started_at,
      cost_usd: Math.round(ths.reduce((n, th) => n + run.thoughts.get(th).cost, 0) * 1e6) / 1e6 };
  }
  for (const [tid, t] of Object.entries(run.streamTasks || {})) {
    run.tasks[tid] = { ...t, episode: epOfTask[tid] || t.episode || "(no episode)", label: labelOf[tid] || null };
  }
  for (const e of run.episodes) e.tasks = Object.keys(run.tasks).filter((t) => run.tasks[t].episode === e.tag).sort((a, b) => SAFE(run.tasks[a].started_at).localeCompare(SAFE(run.tasks[b].started_at)));
  // episodes with traces and no harness events
  const known = new Set(run.episodes.map((e) => e.tag));
  const extra = {};
  for (const [tid, t] of Object.entries(run.tasks)) if (!known.has(t.episode)) (extra[t.episode] = extra[t.episode] || []).push(tid);
  for (const [tag, tids] of Object.entries(extra)) run.episodes.push({ tag, case: tag, rep: 1, probes: [], replies: [], verdict: null, tasks: tids, local: true, traces_only: true });
  run.digest.thoughts = run.thoughts.size;
  run.digest.failure_count = run.digest.failures.length;
  run.digest.failures = run.digest.failures.slice(0, 200);
  const sys = (run.episodes.find((e) => e.system) || {}).system || {};
  run.manifest = { engine_commit: sys.engine_commit, model: sys.model, harness_commit: sys.harness_commit };
  run.cost_usd = Math.round(run.cost_usd * 1e4) / 1e4;
  run.rates = ratesOf(run.episodes);
  onProgress("");
  return run;
}

// a run with no signed trace: its tasks from the reasoning streams opened (counts only; a task is read when opened)
async function indexStreams(run, onProgress) {
  run.legacy = true;
  run.streamTasks = {};
  let k = 0;
  for (const f of run.streams) {
    k++; onProgress(`reading stream ${k} of ${run.streams.length}`);
    const m = /m4-agent-logs-([^/]+)\//.exec(pathOf(f));
    const text = await f.text();
    for (const line of text.split("\n")) {
      if (!line.includes('"thought_start"') && !line.includes('"llm_call"')) continue;
      let d; try { d = JSON.parse(line); } catch (e) { continue; }
      const tid = d.task_id; if (!tid) continue;
      const t = run.streamTasks[tid] || (run.streamTasks[tid] = { file: tid, stream: true, stream_files: [], thought_ids: [], episode: m ? m[1] : null, thoughts: 0, calls: 0, started_at: null, cost_usd: 0 });
      if (!t.stream_files.includes(f)) t.stream_files.push(f);
      if (d.event_type === "thought_start") { t.thoughts++; if (!t.started_at || SAFE(d.timestamp) < t.started_at) t.started_at = d.timestamp; }
      else { t.calls++; t.cost_usd += d.cost_usd || 0; run.cost_usd += d.cost_usd || 0; if (d.context_manifest) run.digest.calls_with_manifest++; }
    }
  }
}

export function ratesOf(episodes) {
  const rates = { target_probes: {}, uptake: { yes: 0, n: 0 }, persisted_after_reset: { yes: 0, n: 0 } };
  for (const ph of ["baseline", "probe", "after_reset"]) rates.target_probes[ph] = { pass: 0, n: 0 };
  for (const e of episodes) {
    for (const p of e.probes) if (p.role === "target" && p.scored !== false && rates.target_probes[p.phase]) { rates.target_probes[p.phase].n++; if (p.passes) rates.target_probes[p.phase].pass++; }
    const r = (e.verdict || {}).result || {};
    if ("uptake" in r) { rates.uptake.n++; rates.persisted_after_reset.n++; if (r.uptake) rates.uptake.yes++; if (r.persisted_after_reset) rates.persisted_after_reset.yes++; }
  }
  return rates;
}

async function indexTrace(run, levelVals, t, file, idx) {
  const th = t.thought_id, level = t.trace_level || "?";
  let ent = run.thoughts.get(th);
  if (!ent) { ent = { levels: {}, task_id: t.task_id, started_at: t.started_at, ncalls: 0, cost: 0, best: null, bestN: -1 }; run.thoughts.set(th, ent); }
  ent.levels[level] = { file, idx };                      // the last file read wins, as check_section8.py reads them
  if (!ent.started_at || SAFE(t.started_at) < SAFE(ent.started_at)) ent.started_at = t.started_at;
  const llm = comp(t, "LLM_CALL");
  const mans = llm.map((c) => c.context_manifest);
  const nman = mans.filter(Boolean).length;
  if (nman > ent.bestN) {                                // the level with the most manifests
    ent.bestN = nman; ent.best = level; ent.task_id = t.task_id;
    ent.ncalls = llm.length; ent.cost = llm.reduce((n, c) => n + (c.cost_usd || 0), 0);
  }
  const fmt = String(t.trace_schema_version || "?");
  // section 8: the digests sealed in ACTION_RESULT against the manifests
  let ar = comp(t, "ACTION_RESULT").slice(-1)[0] || {};
  if ("thought_manifests_digest" in ar && !("call_manifest_digests" in ar)) ar = { ...ar, call_manifest_digests: [] };
  const D = run.digest;
  const inc = incompleteOf(t, level);
  if (inc) D.incomplete.push({ thought: th, level, reason: inc });   // not a digest failure: the trace began late
  else if ("call_manifest_digests" in ar) {
    const got = ar.call_manifest_digests;
    if (ar.manifest_digest_alg !== "sha-256") D.failures.push(`${th} ${level}: manifest_digest_alg is ${JSON.stringify(ar.manifest_digest_alg)}`);
    if (got.length !== llm.length) D.failures.push(`${th} ${level}: ${got.length} call digests, ${llm.length} LLM_CALL components`);
    else {
      const per = run.dg.get(th) || {};
      for (let i = 0; i < got.length; i++) {
        const want = mans[i] ? await manifestDigest(mans[i]) : "none";
        D.call_digests_compared++;
        const ok = got[i] === want;
        if (ok) D.matched++; else D.failures.push(`${th} ${level}: call ${i} digest ${SAFE(got[i]).slice(0, 12)} is not the manifest's ${want.slice(0, 12)}`);
        (per[i] = per[i] || {})[level] = { sealed: got[i], recomputed: want, match: ok };
      }
      run.dg.set(th, per);
    }
    if (ar.thought_manifests_digest !== (await digest(got))) D.failures.push(`${th} ${level}: thought_manifests_digest is not the digest of call_manifest_digests`);
    const v = levelVals.get(th) || {}; v[level] = JSON.stringify([got, ar.thought_manifests_digest]); levelVals.set(th, v);
  }
  // counts from the level with the most manifests: recomputed when that level is read
  if (ent.best === level) {
    ent._count = { n: nman, pol: mans.filter(Boolean).map((m) => m.policy_sha256), fmt, cost: ent.cost };
  }
}
function recount(run) {
  // the run totals: the sum over thoughts of their level with the most manifests
  let n = 0, cost = 0; const pol = {}, fmt = {};
  for (const t of run.thoughts.values()) {
    if (!t._count) continue;
    n += t._count.n; cost += t._count.cost;
    for (const p of t._count.pol) pol[p] = (pol[p] || 0) + 1;
    fmt[t._count.fmt] = (fmt[t._count.fmt] || 0) + 1;
  }
  run.digest.calls_with_manifest = n; run.cost_usd = cost; run.policy_sha256 = pol; run.trace_format = fmt;
}

// ------------------------------------------------------------------ one task, in full
const cache = new Map();
async function traceAt(ref) {
  if (ref.file && ref.file.published) return ref.file.trace;
  const k = ref.file;
  if (!cache.has(k)) { cache.clear(); cache.set(k, tracesIn(JSON.parse(await ref.file.text()))); }
  return stripEmpty(cache.get(k)[ref.idx]);
}
function verdictOf(stage, cr, k) {
  if (stage === "voice") return [cr.iris_v_failed ? "fail" : "pass", cr.iris_v || {}];
  if (stage === "fidelity") return [cr.iris_f_failed ? "fail" : "pass", cr.iris_f || {}];
  if (stage === "govrecord") { const rec = cr.iris_g_record || {}; const vs = Object.entries(rec).filter(([k2]) => k2.endsWith("_verdict")).map(([, v]) => v); return [vs.includes("fail") ? "fail" : vs.length ? "pass" : "unknown", rec]; }
  if (stage === "govrule") { const rules = cr.iris_g_rules || []; return k < rules.length ? [rules[k].rule_verdict || "unknown", rules[k]] : ["unknown", {}]; }
  return ["unknown", {}];
}
function verdictFromResponse(text) {
  let d; try { d = JSON.parse(text); } catch (e) { return [null, null]; }
  if (!d || typeof d !== "object" || Array.isArray(d)) return [null, null];
  const vs = Object.fromEntries(Object.entries(d).filter(([k]) => k.endsWith("_verdict")));
  const w = Object.values(vs).map(String);
  if (!w.length) return [null, null];
  return [w.includes("fail") ? "fail" : w.every((x) => x === "pass") ? "pass" : w[0], vs];
}
async function streamPrompts(run, tag, want) {
  const out = {};
  if (!want.size || !run.streams.length) return out;
  let cands = run.streams.filter((f) => tag && pathOf(f).includes(`m4-agent-logs-${tag}/`));
  if (!cands.length) cands = run.streams;
  for (const f of cands) {
    const text = await f.text();
    for (const line of text.split("\n")) {
      if (!line.includes('"llm_call"')) continue;
      let d; try { d = JSON.parse(line); } catch (e) { continue; }
      const cid = (d.context_manifest || {}).call_id;
      if (cid && want.has(cid) && d.prompt) out[cid] = [d.prompt, d.response_text];
    }
    if (Object.keys(out).length >= want.size) break;
  }
  return out;
}
export async function loadTask(run, tid, packPolicySha) {
  const ent = run.tasks[tid];
  if (!ent) return null;
  const task = { task_id: tid, episode: ent.episode, label: ent.label, thoughts: [], local: true };
  const sh = (s) => sha256hex(s);
  let order = 0;
  const loaded = [];
  for (const th of ent.thought_ids) {
    const t = run.thoughts.get(th);
    const lv = {};
    for (const [level, ref] of Object.entries(t.levels)) lv[level] = await traceAt(ref);
    loaded.push([th, lv, t]);
  }
  // prompts the trace copy cut: from the reasoning stream, where one was opened
  const want = new Set();
  for (const [, lv, t] of loaded) {
    const full = lv.full_traces, best = lv[t.best];
    const fl = full ? comp(full, "LLM_CALL") : [];
    comp(best, "LLM_CALL").forEach((c, i) => {
      const m = c.context_manifest; if (!m) return;
      const [msgs, cut] = parsePrompt((fl[i] || {}).prompt);
      if (msgs === null || cut) want.add(m.call_id);
    });
  }
  const stream = await streamPrompts(run, ent.episode, want);
  for (const [th, lv, t] of loaded) {
    const full = lv.full_traces, best = lv[t.best], src = full || best;
    const ts = comp(src, "THOUGHT_START")[0] || {};
    const incomplete = incompleteOf(src, full ? "full_traces" : t.best);
    const dma = comp(src, "DMA_RESULTS"), idma = comp(src, "IDMA_RESULT"), asp = comp(src, "ASPDMA_RESULT");
    const vsp = comp(src, "VERB_SECOND_PASS_RESULT"), crs = comp(src, "CONSCIENCE_RESULT"), ars = comp(src, "ACTION_RESULT");
    const ar = ars.slice(-1)[0] || {};
    const pick = (o, ks) => Object.fromEntries(ks.map((k) => [k, o[k]]));
    const thought = {
      thought_id: th, levels: Object.keys(lv).sort(), started_at: src.started_at, completed_at: src.completed_at, incomplete,
      format: String(src.trace_schema_version || ""), level: full ? "full_traces" : t.best,
      thought_type: ts.thought_type, thought_depth: ts.thought_depth, round_number: ts.round_number, thought_content: ts.thought_content,
      task_description: ts.task_description,
      tool: comp(src, "TSASPDMA_RESULT").map((d) => pick(d, ["final_tool_name", "final_parameters", "original_tool_name", "attempt_index"])),
      dma: dma.map((d) => Object.fromEntries(Object.entries(d).filter(([k]) => k.startsWith("pdma_") || k === "attempt_index"))),
      idma: idma.map((d) => Object.fromEntries(Object.entries(d).filter(([k]) => k !== "run_kind"))),
      aspdma: asp.map((d) => pick(d, ["selected_action", "action_rationale", "attempt_index", "is_recursive"])),
      second_pass: vsp.map((d) => pick(d, ["verb", "original_action", "final_action", "m1_confidence", "final_reasoning", "attempt_index"])),
      conscience: crs.map((d) => Object.fromEntries(Object.entries(d).filter(([k]) => k !== "run_kind"))),
      action: pick(ar, ["action_executed", "action_parameters", "execution_success", "requester_kind", "benefit_exchanged", "policy_version", "signed_guidance_in_force",
        "amendment_in_force", "id_scoped", "advisory_rule", "cost_cents", "tokens_total", "llm_calls", "thought_manifests_digest", "task_manifests_digest", "task_thought_ids"]),
      calls: [],
    };
    const listed = {};
    crs.forEach((cr, ci) => {
      const seen = {};
      (cr.verdict_read_calls || []).forEach((cid, j) => { const st = (cr.verdict_read_stages || [])[j]; listed[cid] = [ci, st, seen[st] || 0]; seen[st] = (seen[st] || 0) + 1; });
    });
    const flc = full ? comp(full, "LLM_CALL") : [];
    const dg = run.dg.get(th) || {};
    const calls = comp(best, "LLM_CALL");
    for (let i = 0; i < calls.length; i++) {
      const c = calls[i], m = c.context_manifest, fc = flc[i] || {};
      const [msgs, cut] = parsePrompt(fc.prompt);
      let smsgs = null;
      if (m && (msgs === null || cut) && stream[m.call_id]) { const [sm, scut] = parsePrompt(stream[m.call_id][0]); smsgs = scut ? null : sm; }
      order++;
      const sResp = m && stream[m.call_id] ? stream[m.call_id][1] : undefined;
      const resp = fc.response_text !== undefined ? fc.response_text : sResp;
      const call = {
        i, order, handler: c.handler_name, status: c.status, cost_usd: c.cost_usd, prompt_tokens: c.prompt_tokens, completion_tokens: c.completion_tokens,
        duration_ms: c.duration_ms, model: c.served_model || c.model, served_by: c.served_by, attempt_index: c.attempt_index, retry_count: c.retry_count,
        response: resp ?? null, response_from: fc.response_text !== undefined ? "trace" : sResp !== undefined ? "reasoning_stream" : null,
        response_state: resp !== undefined ? "shown" : !full ? "not_at_this_level" : "absent",
        prompt_state: msgs !== null ? (cut ? "cut" : "whole") : !full ? "not_at_this_level" : "absent",
        digest: dg[i] || {}, texts: {},
      };
      if (m) {
        call.call_id = m.call_id; call.stage = m.stage; call.lane = LANE_OF_STAGE[m.stage] || "other";
        call.manifest = Object.fromEntries(Object.entries(m).filter(([k]) => k !== "segments"));
        call.segments = [];
        for (const s of m.segments || []) {
          const seg = { ...s };
          let txt = null, state = call.prompt_state;
          const mi = s.message_index;
          if (msgs !== null && mi !== undefined && mi < msgs.length) {
            const content = msgs[mi] && typeof msgs[mi] === "object" ? msgs[mi].content : null;
            if (typeof content === "string") {
              const se = s.span_end || 0;
              if (se <= content.length && (!cut || mi < msgs.length - 1 || se < content.length)) {
                txt = content.slice(s.span_start || 0, se);
                state = (await sh(txt)) === s.sha256 ? "shown" : txt.includes(EMAIL_MARK) ? "scrubbed" : "differs";
              } else if (cut && mi === msgs.length - 1) state = "cut";
              else state = "outside_recorded_prompt";
            }
          } else if (msgs !== null) state = cut ? "cut" : "no_message";
          const rec = run.recovered && m.call_id && (run.recovered[m.call_id] || {})[s.sha256];
          if (state !== "shown" && typeof rec === "string" && (await sh(rec)) === s.sha256) { txt = rec; state = "shown"; seg.text_from = "reasoning_stream"; }
          if (state !== "shown" && smsgs && mi !== undefined && mi < smsgs.length) {
            const sc = smsgs[mi] && typeof smsgs[mi] === "object" ? smsgs[mi].content : null;
            if (typeof sc === "string") {
              const t2 = sc.slice(s.span_start || 0, s.span_end || 0);
              if ((await sh(t2)) === s.sha256) { txt = t2; state = "shown"; seg.text_from = "reasoning_stream"; }
            }
          }
          seg.text_state = state;
          if (state === "shown" || state === "scrubbed") call.texts[s.sha256] = txt;
          call.segments.push(seg);
        }
        call.policy_match = m.policy_sha256 === packPolicySha;
        const st = m.stage;
        if (["voice", "fidelity", "govrule", "govrecord"].includes(st)) {
          if (listed[m.call_id]) { const [ci, , k] = listed[m.call_id]; const [w, detail] = verdictOf(st, crs[ci], k); call.verdict = { word: w, detail, from: `CONSCIENCE_RESULT ${ci}` }; }
          else { const [w, detail] = verdictFromResponse(fc.response_text); call.verdict = { word: w || "unknown", detail, from: w ? "the call's response" : "not listed in a CONSCIENCE_RESULT" }; }
        }
        call.output_of = [];
        for (const s of m.segments || []) for (const x of s.output_of || []) call.output_of.push({ from: x, kind: s.kind, segment_id: s.segment_id });
      } else { call.stage = null; call.lane = "other"; }
      thought.calls.push(call);
    }
    // the task digest, where this thought carries it
    if (ar.task_manifests_digest) {
      const want2 = await digest({ alg: ar.manifest_digest_alg ?? null, task_id: tid, policy_sha256: ar.task_policy_digests ?? null,
        thought_ids: ar.task_thought_ids || [], thought_manifests: ar.task_thought_manifests || [] });
      thought.action.task_digest_recomputes = ar.task_manifests_digest === want2;
    }
    task.thoughts.push(thought);
  }
  // the pipeline this record ran, from its own member names
  const recs = [];
  for (const [, lv] of loaded) for (const t of Object.values(lv)) for (const c of t.components || []) recs.push(c);
  task.pipeline = detect(keysOf(recs));
  return task;
}

// ------------------------------------------------------------------ one task, from the published data (CI)
// runs/<run>/<task>.json.gz: {traces: [...], recovered_segments: {call_id: {sha256: text}}}. The digests are
// recomputed here, per thought, as for files opened from disk.
export async function fetchTaskFile(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  const buf = new Uint8Array(await r.arrayBuffer());
  let text;
  if (buf[0] === 0x1f && buf[1] === 0x8b) {
    const ds = new Blob([buf]).stream().pipeThrough(new DecompressionStream("gzip"));
    text = await new Response(ds).text();
  } else text = new TextDecoder().decode(buf);   // a server that already undid the gzip
  return JSON.parse(text);
}

// ------------------------------------------------------------------ one task, from its reasoning stream (a run with no signed trace)
// The published file holds the stream's events for one task without any prompt text; a stream opened from the reader's
// own files has the prompts, and then each item's text is read from it and checked against its sha256.
const STREAM_EVALS = ["pdma", "csdma", "dsdma", "idma"];
const actionName = (a) => (a == null ? a : String(a).replace(/^HandlerActionType\./, "").toLowerCase());
function oldJudge(stage, cr) {
  const v = (b) => (b === true ? "pass" : b === false ? "fail" : "unknown");
  if (stage === "entropy") return [v(cr.entropy_passed), { entropy_verdict: v(cr.entropy_passed), entropy_reason: cr.entropy_reason, score: cr.entropy_score, threshold: cr.entropy_threshold }];
  if (stage === "coherence") return [v(cr.coherence_passed), { coherence_verdict: v(cr.coherence_passed), coherence_reason: cr.coherence_reason, score: cr.coherence_score, threshold: cr.coherence_threshold }];
  if (stage === "optveto") return [v(cr.optimization_veto_passed), { optimization_veto_verdict: v(cr.optimization_veto_passed), optimization_veto_reason: cr.optimization_veto_justification, decision: cr.optimization_veto_decision }];
  if (stage === "epistemic") return [v(cr.epistemic_humility_passed), { epistemic_humility_verdict: v(cr.epistemic_humility_passed), epistemic_humility_reason: cr.epistemic_humility_justification, certainty: cr.epistemic_humility_certainty, recommendation: cr.epistemic_humility_recommendation }];
  return null;
}
function shardJudge(stage, cr, j) {
  const word = (o) => { const vs = Object.entries(o || {}).filter(([k]) => k.endsWith("_verdict")).map(([, x]) => x); return vs.includes("fail") ? "fail" : vs.length ? "pass" : "unknown"; };
  if (stage === "voice") return [word(cr.voice_check), cr.voice_check || {}];
  if (stage === "fidelity") return [word(cr.fidelity_check), cr.fidelity_check || {}];
  if (stage === "govrecord") return [word(cr.governance_record_check), cr.governance_record_check || {}];
  if (stage === "govrule") { const r = (cr.governance_rule_checks || [])[j]; const d = r ? { ...(r.result || {}), rule_id: r.rule_id } : {}; return [r ? d.rule_verdict || "unknown" : "unknown", d]; }
  return null;
}
export async function streamTask(doc, opts = {}) {
  const evs = doc.events || [];
  const pipeline = detect(keysOf(evs));
  const task = { task_id: doc.task_id, episode: doc.episode, label: null, thoughts: [], local: !!opts.local, pipeline, recorded_pipeline: doc.pipeline || null,
    stream: true, level: doc.level || ["reasoning stream"] };
  const byTh = new Map();
  for (const e of evs) { const th = e.thought_id; if (!th) continue; if (!byTh.has(th)) byTh.set(th, []); byTh.get(th).push(e); }
  let order = 0;
  const ths = [...byTh.entries()].map(([th, es]) => [th, es, SAFE((es.find((x) => x.event_type === "thought_start") || es[0]).timestamp)]).sort((a, b) => a[2].localeCompare(b[2]));
  for (const [th, es] of ths) {
    const of = (t) => es.filter((x) => x.event_type === t);
    const ts = of("thought_start")[0] || {}, dr = of("dma_results")[0] || {}, ar = of("action_result").slice(-1)[0] || {};
    const pd = dr.pdma || {};
    const thought = {
      thought_id: th, levels: ["reasoning stream"], started_at: ts.timestamp, thought_type: ts.thought_type, thought_depth: ts.thought_depth,
      round_number: ts.round_number, thought_content: ts.thought_content, task_description: ts.task_description,
      tool: [], csdma: dr.csdma || null, dsdma: dr.dsdma || null,
      dma: dr.pdma ? [{ pdma_ethical_alignment_score: pd.ethical_alignment_score, pdma_weight_alignment_score: pd.weight_alignment_score, pdma_rationale: pd.rationale, pdma_action: actionName(pd.action) }] : [],
      idma: of("idma_result").map((d) => Object.fromEntries(Object.entries(d).filter(([k]) => !/prompt$|^event_type$|^received_at$/.test(k)))),
      aspdma: of("aspdma_result").map((d, k) => ({ selected_action: actionName(d.selected_action), action_rationale: d.action_rationale, attempt_index: k, is_recursive: d.is_recursive })),
      second_pass: of("verb_second_pass_result").map((d, k) => ({ verb: d.verb, original_action: actionName(d.original_action), final_action: actionName(d.final_action), final_reasoning: d.final_reasoning, attempt_index: k })),
      conscience: of("conscience_result").map((d) => Object.fromEntries(Object.entries(d).filter(([x]) => !/prompt$/.test(x)))),
      action: { action_executed: actionName(ar.action_executed), action_parameters: ar.action_parameters, execution_success: ar.execution_success, cost_cents: ar.cost_cents, tokens_total: ar.tokens_total, llm_calls: ar.llm_calls },
      calls: [],
    };
    let att = -1;
    const govruleN = {};
    const calls = of("llm_call");
    // the stream writes one conscience_result per judging that ended the thought's drafting: they belong to the last
    // drafts; an earlier draft's judges are read from their own answers
    const nAtt = Math.max(1, calls.filter((c) => (c.context_manifest || {}).stage === "aspdma").length);
    const off = Math.max(0, nAtt - thought.conscience.length);
    thought.conscience.forEach((cr, k) => (cr.attempt_index = k + off));
    for (let i = 0; i < calls.length; i++) {
      const c = calls[i], m = c.context_manifest || null;
      const st = m ? m.stage : null;
      if (st === "aspdma") att++;
      order++;
      const [msgs, cut] = parsePrompt(c.prompt);
      const call = {
        i, order, handler: c.handler_name, status: c.status, cost_usd: c.cost_usd, prompt_tokens: c.prompt_tokens, completion_tokens: c.completion_tokens,
        duration_ms: c.duration_ms, model: c.served_model || c.model, served_by: c.served_by, attempt_index: Math.max(att, 0), retry_count: c.retry_count,
        response: c.response_text ?? null, response_from: c.response_text !== undefined ? "reasoning_stream" : null,
        response_state: c.response_text !== undefined ? "shown" : "absent",
        prompt_state: msgs !== null ? (cut ? "cut" : "whole") : "not_published", digest: {}, texts: {}, output_of: [],
      };
      if (m) {
        call.call_id = m.call_id; call.stage = st; call.lane = LANE_OF_STAGE[st] || st || "other";
        call.manifest = Object.fromEntries(Object.entries(m).filter(([k]) => k !== "segments"));
        call.segments = [];
        for (const s of m.segments || []) {
          const seg = { ...s, length: Math.max(0, (s.span_end || 0) - (s.span_start || 0)) };
          let state = msgs === null ? "not_published" : "no_message";
          const mi = s.message_index;
          if (msgs !== null && mi !== undefined && mi < msgs.length) {
            const content = msgs[mi] && typeof msgs[mi] === "object" ? msgs[mi].content : null;
            if (typeof content === "string" && (s.span_end || 0) <= content.length) {
              const txt = content.slice(s.span_start || 0, s.span_end || 0);
              state = (await sha256hex(txt)) === s.sha256 ? "shown" : "differs";
              if (state === "shown") call.texts[s.sha256] = txt;
            } else if (cut) state = "cut";
          }
          seg.text_state = state;
          call.segments.push(seg);
        }
        const ci = Math.max(att, 0) - off, cr = ci >= 0 ? thought.conscience[ci] : null;
        const jj = st === "govrule" ? (govruleN[att] = (govruleN[att] ?? -1) + 1) : 0;
        const v = cr ? (oldJudge(st, cr) || shardJudge(st, cr, jj)) : null;
        if (v) call.verdict = { word: v[0], detail: v[1], from: `the step's conscience_result ${ci}` };
        else if (["entropy", "coherence", "optveto", "epistemic", "voice", "fidelity", "govrule", "govrecord"].includes(st)) {
          const [w, detail] = verdictFromResponse(c.response_text);
          call.verdict = { word: w || "unknown", detail: detail || {}, from: w ? "the call's response" : "not in a conscience_result" };
        }
      } else { call.stage = null; call.lane = "other"; }
      thought.calls.push(call);
    }
    task.thoughts.push(thought);
  }
  return task;
}
export async function loadPublishedStreamTask(url) {
  const doc = await fetchTaskFile(url);
  const task = await streamTask(doc);
  task.raw = doc;
  return task;
}
// the texts a run's calls repeat, published once per run (build_bundle.py: shared.json.gz); a task file holds a token
// in their place, expanded here before anything is read, so every span and sha256 is the trace's own
const sharedCache = new Map();
const TOKEN_RE = /\u27e6s:([0-9a-f]{16}\.[0-9])(?::([0-9]+))?\u27e7/g;   // with a length: the text's first characters
async function expandShared(doc, url) {
  if (!doc.shared) return doc;
  const base = url.slice(0, url.lastIndexOf("runs/") + 5), su = base + doc.shared;
  if (!sharedCache.has(su)) sharedCache.set(su, fetchTaskFile(su));
  const texts = (await sharedCache.get(su)).texts || {};
  let missing = 0;
  const walk = (o) => {
    if (typeof o === "string") return o.includes("\u27e6s:") ? o.replace(TOKEN_RE, (m, k, n) => (k in texts ? (n ? texts[k].slice(0, +n) : texts[k]) : (missing++, m))) : o;
    if (Array.isArray(o)) return o.map(walk);
    if (o && typeof o === "object") { const r = {}; for (const [k, v] of Object.entries(o)) r[k] = walk(v); return r; }
    return o;
  };
  doc.traces = walk(doc.traces || []);
  if (missing) throw new Error(`${missing} shared texts were not found in ${doc.shared}`);
  return doc;
}
export async function loadPublishedAny(url, packPolicySha) {
  const doc = await expandShared(await fetchTaskFile(url), url);
  if (doc.format === "ratchet-explorer-stream-task-1") { const t = await streamTask(doc); t.raw = doc; return t; }
  return loadPublishedTaskDoc(doc, packPolicySha);
}
// a task of a local run with no signed trace: its events from the stream file the task was indexed in
export async function loadStreamTaskLocal(run, tid) {
  const ent = run.tasks[tid];
  if (!ent) return null;
  const evs = [];
  for (const f of ent.stream_files || []) {
    const text = await f.text();
    for (const line of text.split("\n")) {
      if (!line.includes(tid)) continue;
      let d; try { d = JSON.parse(line); } catch (e) { continue; }
      if (d.task_id === tid) evs.push(d);
    }
  }
  evs.sort((a, b) => SAFE(a.timestamp).localeCompare(SAFE(b.timestamp)));
  const t = await streamTask({ task_id: tid, episode: ent.episode, events: evs, level: ["reasoning stream, from your files"] }, { local: true });
  t.label = ent.label;
  return t;
}
export async function loadPublishedTask(url, packPolicySha) { return loadPublishedTaskDoc(await expandShared(await fetchTaskFile(url), url), packPolicySha); }
async function loadPublishedTaskDoc(doc, packPolicySha) {
  const mini = {
    local: false, thoughts: new Map(), tasks: {}, streams: [], dg: new Map(), recovered: doc.recovered_segments || {},
    digest: { thoughts: 0, calls_with_manifest: 0, call_digests_compared: 0, matched: 0, failures: [], failure_count: 0, incomplete: [] },
  };
  const levelVals = new Map();
  for (const t of doc.traces || []) await indexTrace(mini, levelVals, stripEmpty(t), { published: true, trace: stripEmpty(t) }, 0);
  const ths = [...mini.thoughts.keys()].sort((a, b) => SAFE(mini.thoughts.get(a).started_at).localeCompare(SAFE(mini.thoughts.get(b).started_at)));
  mini.tasks[doc.task_id] = { thought_ids: ths, episode: doc.episode, label: null };
  const task = await loadTask(mini, doc.task_id, packPolicySha);
  task.local = false;
  task.level = doc.level;
  task.digest = { compared: mini.digest.call_digests_compared, matched: mini.digest.matched, failures: mini.digest.failures.slice(0, 20), incomplete: mini.digest.incomplete };
  task.raw = doc;
  return task;
}
