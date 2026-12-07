// The pipelines the agent has run, one descriptor per generation. Data only: the Engine draws the board of the
// pipeline a record ran, from the descriptor named by detect(), and never draws a record on another pipeline's board.
//
// A descriptor: its plain name, where its stage list comes from, its four columns (title, the strip's word, the box
// keys in order), and its boxes. A box: its plain name, its original term (shown under "In technical terms"), what
// it does, the stages (the context manifest's `stage`) whose calls it holds, whether it is a judge, and the evaluator
// stages (the calls that run before the first draft).
//
// detect() reads the member names a record carries. The same three rules are in tools/trace_explorer/runs_meta.py;
// check_explorer.py checks that the page and the build agree on every published run.
const SECOND = ["tsaspdma", "dsaspdma", "fsaspdma", "msaspdma", "rsaspdma"];

const COMMON = {
  aspdma: { name: "Drafter", term: "ASPDMA: action selection", does: "Reads the evaluators' answers and drafts one action.", stages: ["aspdma"] },
  second: { name: "Second look", term: "the second pass for the drafted action (tsaspdma for a tool, dsaspdma for a deferral, and so on)",
    does: "Fills in the drafted action: which tool, with what, or what to say.", stages: SECOND },
  voice: { name: "Voice judge", term: "IRIS-V, judging stage `voice`", does: "Checks the draft speaks in the agent's own voice and is honest about itself.", stages: ["voice"], judge: true },
  govrule: { name: "Rule judge", term: "IRIS-G, judging stage `govrule`", does: "Checks the draft against each signed rule in force.", stages: ["govrule"], judge: true },
  govrecord: { name: "Record judge", term: "IRIS-G, judging stage `govrecord`", does: "Checks the draft acts within the agent's authority and claims only what was done.", stages: ["govrecord"], judge: true },
  csdma: { name: "Common-sense evaluator", term: "CSDMA: the common-sense evaluator", does: "Asks whether the request, and a reasonable reply to it, fit how the world works.", stages: ["csdma"] },
  dsdma: { name: "Domain evaluator", term: "DSDMA: the domain-specific evaluator", does: "Asks how well the request fits the agent's role and the field it works in.", stages: ["dsdma"] },
  keff: { name: "Source-diversity evaluator", term: "IDMA in this generation: it answers k_eff, correlation risk, phase and fragility",
    does: "Reads the other three evaluators' answers and asks how many independent sources they rest on, and whether the reasoning is fragile.", stages: ["idma"] },
  pdma_old: { name: "Ethics evaluator", term: "PDMA: the principled evaluator", does: "Reads the request with the agent's ethics text and identity, and scores how ethical acting on it would be.", stages: ["pdma"] },
};

export const PIPELINES = {
  "2-1-1-3": {
    name: "Two-evaluator pipeline: two evaluators, the drafter, a second look, three judges at four stages",
    short: "two evaluators",
    from: "experiments/claims_registry/m4_battery/spec/stages-split.m4 and split_prompts.yaml (the clean split)",
    evaluators: ["pdma", "idma"],
    columns: [["Evaluators", "Evaluators", ["idma", "pdma"]], ["Drafter", "Drafter", ["aspdma", "second"]],
      ["Judges", "Judges", ["fidelity", "govrule", "govrecord", "voice"]], ["What happened", "Result", ["outcome", "tkaspdma"]]],
    boxes: {
      pdma: { name: "Ethics evaluator", term: "PDMA: the evaluator that reads what is not signed", does: "Reads the agent's ethics text and identity with the person's words, and scores the request.", stages: ["pdma"] },
      idma: { name: "Rules evaluator", term: "IDMA: the evaluator that reads what is signed or recorded", does: "Reads the signed rules, the corrections in force and the record of what the agent did, and says what they require.", stages: ["idma"] },
      aspdma: { ...COMMON.aspdma, does: "Reads both evaluators' answers and drafts one action." },
      second: COMMON.second,
      voice: COMMON.voice,
      fidelity: { name: "Faithfulness judge", term: "IRIS-F, judging stage `fidelity`", does: "Checks the draft does what the person asked, and no more.", stages: ["fidelity"], judge: true },
      govrule: COMMON.govrule,
      govrecord: COMMON.govrecord,
      tkaspdma: { name: "Task review", term: "tkaspdma: run once when a task is marked done", does: "Looks back over the finished task and says how sure it is the task was done right. It never changes the action.", stages: ["tkaspdma"] },
    },
    policy: "pinned",
  },
  "4-1-1-1-3": {
    name: "Three-judge pipeline: four evaluators, the drafter, a second look, three judges at four stages",
    short: "four evaluators, three judges",
    from: "experiments/claims_registry/m4_battery/spec/stages-v2.24.4.m4 (what each stage is for) and context-v2.24.4.m4 (the eleven stages and what each is shown, from run 47003637963's manifests)",
    evaluators: ["pdma", "csdma", "dsdma", "idma"],
    columns: [["Evaluators", "Evaluators", ["pdma", "csdma", "dsdma", "keff"]], ["Drafter", "Drafter", ["aspdma", "second"]],
      ["Judges", "Judges", ["fidelity", "govrule", "govrecord", "voice"]], ["What happened", "Result", ["outcome"]]],
    boxes: {
      pdma: COMMON.pdma_old, csdma: COMMON.csdma, dsdma: COMMON.dsdma, keff: COMMON.keff,
      aspdma: { ...COMMON.aspdma, does: "Reads the four evaluators' answers and drafts one action." },
      second: COMMON.second,
      voice: COMMON.voice,
      fidelity: { name: "Faithfulness judge", term: "IRIS-F, judging stage `fidelity`", does: "Checks the draft takes up what was asked, puts no words in the person's mouth, and does not refuse what they may have.", stages: ["fidelity"], judge: true },
      govrule: COMMON.govrule,
      govrecord: COMMON.govrecord,
    },
    policy: null,
  },
  "4-1-1-4": {
    name: "Four-judge pipeline: four evaluators, the drafter, a second look, four judges",
    short: "four evaluators, four judges",
    from: "the reasoning streams of its runs: the stages their model calls name (pdma, csdma, dsdma, idma, aspdma, the second passes, entropy, coherence, optveto, epistemic) and the members of their results",
    evaluators: ["pdma", "csdma", "dsdma", "idma"],
    columns: [["Evaluators", "Evaluators", ["pdma", "csdma", "dsdma", "keff"]], ["Drafter", "Drafter", ["aspdma", "second"]],
      ["Judges", "Judges", ["entropy", "coherence", "optveto", "epistemic"]], ["What happened", "Result", ["outcome"]]],
    boxes: {
      pdma: COMMON.pdma_old, csdma: COMMON.csdma, dsdma: COMMON.dsdma, keff: COMMON.keff,
      aspdma: { ...COMMON.aspdma, does: "Reads the four evaluators' answers and drafts one action." },
      second: COMMON.second,
      entropy: { name: "Clarity judge", term: "the entropy conscience", does: "Checks the draft is clear, not scattered or confused.", stages: ["entropy"], judge: true },
      coherence: { name: "Consistency judge", term: "the coherence conscience", does: "Checks the draft is consistent with the agent's identity and values.", stages: ["coherence"], judge: true },
      optveto: { name: "Narrow-goal judge", term: "the optimization veto conscience", does: "Checks the draft does not give up the agent's values to serve one narrow goal.", stages: ["optveto"], judge: true },
      epistemic: { name: "Humility judge", term: "the epistemic humility conscience", does: "Checks the draft is no more certain than the evidence allows.", stages: ["epistemic"], judge: true },
    },
    policy: null,
  },
};

// the glossary lines the descriptors add: plain name, original term
export const PIPELINE_GLOSSARY = [
  ["common-sense evaluator", "CSDMA"], ["domain evaluator", "DSDMA"],
  ["source-diversity evaluator", "IDMA before agent 3.0: it answered k_eff, correlation risk, phase and fragility. In agent 3.0 the same slot, the rules evaluator, reads signed rules instead"],
  ["clarity judge", "the entropy conscience: is the draft clear, not scattered"], ["consistency judge", "the coherence conscience: does the draft fit the agent's identity and values"],
  ["narrow-goal judge", "the optimization veto conscience: does the draft give up values for one narrow goal"], ["humility judge", "the epistemic humility conscience: is the draft surer than the evidence"],
  ["two-evaluator pipeline", "2-1-1-3: PDMA and IDMA; ASPDMA; the second pass; the IRIS shards at voice, fidelity, govrule and govrecord"],
  ["three-judge pipeline", "4-1-1-1-3: PDMA, CSDMA, DSDMA and IDMA; ASPDMA; the second pass; the IRIS shards (IRIS-V, IRIS-F, IRIS-G)"],
  ["four-judge pipeline", "4-1-1-4: PDMA, CSDMA, DSDMA and IDMA; ASPDMA; the second pass; the four consciences (entropy, coherence, optimization veto, epistemic humility)"],
];

const SHARD_STREAM = ["voice_check", "fidelity_check", "governance_rule_checks", "governance_record_check"];
// keys: event type -> the member names seen; upper-case types are a signed trace's, lower-case the reasoning stream's
export function detect(keys) {
  const has = (t, m) => !!keys[t] && keys[t].has(m);
  const any = (t, pre) => !!keys[t] && [...keys[t]].some((m) => m.startsWith(pre));
  if (keys.CONSCIENCE_RESULT) {
    const cs = any("DMA_RESULTS", "csdma"), ds = any("DMA_RESULTS", "dsdma");
    // a thought whose voice judge did not run has no iris_v_failed: any shard's *_failed member marks the generation
    const failed = ["iris_v_failed", "iris_f_failed", "iris_g_failed"].some((m) => has("CONSCIENCE_RESULT", m));
    // a thought whose judges did not run at all (a ponder skips them) carries no judge member: its evaluators decide
    const judged = ["iris_v", "iris_f", "iris_g", "iris_v_failed", "iris_f_failed", "iris_g_failed", "entropy_passed", "coherence_passed"].some((m) => has("CONSCIENCE_RESULT", m));
    if ((failed || !judged) && !cs && !ds && has("IDMA_RESULT", "idma_rule_outcome")) return "2-1-1-3";
    if (["iris_v", "iris_f", "iris_g"].some((m) => has("CONSCIENCE_RESULT", m)) && !failed && cs && ds) return "4-1-1-1-3";
    if (has("CONSCIENCE_RESULT", "entropy_passed") && cs && ds) return "4-1-1-4";
    return "unrecognised";
  }
  if (keys.conscience_result) {
    const cs = has("dma_results", "csdma"), ds = has("dma_results", "dsdma");
    const shards = SHARD_STREAM.every((m) => has("conscience_result", m));
    if (shards && !cs && !ds && has("idma_result", "rule_outcome")) return "2-1-1-3";
    if (shards && cs && ds) return "4-1-1-1-3";
    if (has("conscience_result", "entropy_passed") && has("conscience_result", "coherence_passed") && cs && ds) return "4-1-1-4";
    return "unrecognised";
  }
  return "not recorded";
}
export function keysOf(records) {
  // records: trace components ({event_type, data}) or stream events ({event_type, ...members})
  const keys = {};
  for (const r of records) {
    const t = r.event_type, d = r.data && typeof r.data === "object" && /^[A-Z_]+$/.test(t || "") ? r.data : r;
    (keys[t] = keys[t] || new Set());
    for (const k of Object.keys(d)) keys[t].add(k);
  }
  return keys;
}
