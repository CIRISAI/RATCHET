"""What one downloaded Market 4 run says about itself: the pipeline it ran, its agent version, its model, whether its
model calls were real, its run kind and trace format. Read from the run's own files, never from its date.

  python3 runs_meta.py <run dir>      prints the result as JSON

The pipeline is detected from three sources, in this order of preference, and the sources present must agree:
  1. signed traces (m4-traces-*/**/trace-*.json or lens-batch-*.json): upper-case component types;
  2. the reasoning stream (m4-agent-logs-*/**/reasoning_stream.jsonl): lower-case event types;
  3. the episode record (m4-raw-*/*.jsonl): the handler names a probe event lists for its model calls.
The rules are the member names each generation of the agent writes (pipelines.js in docs/explorer holds the same
three rules for the page; check_explorer.py checks that the page and this file agree on every published run):
  2-1-1-3    judges' members iris_v_failed / voice_check... (or no judge member at all: a ponder skips the
             judges), no common-sense or domain evaluator, the rules evaluator answers rule_outcome
  4-1-1-1-3  the three IRIS judges' members, with the common-sense and domain evaluators
  4-1-1-4    entropy and coherence judges' members, with the common-sense and domain evaluators
In the episode record the same rules read the handler names: voice_conscience and fidelity_conscience with
IDMAEvaluator and neither CSDMAEvaluator nor BaseDSDMA is 2-1-1-3; with both of those it is 4-1-1-1-3;
entropy_conscience and coherence_conscience with both is 4-1-1-4.
A run none of whose sources is present is "not recorded"; one whose members fit no rule is "unrecognised".
"""
import collections, glob, json, os, sys

PIPELINES = ("2-1-1-3", "4-1-1-1-3", "4-1-1-4")
SHARD_STREAM = {"voice_check", "fidelity_check", "governance_rule_checks", "governance_record_check"}
HANDLERS = {"4-1-1-4": {"entropy_conscience", "coherence_conscience"}, "4-1-1-1-3": {"voice_conscience", "fidelity_conscience"}}


def from_trace(E):
    dma, con, idma = E.get("DMA_RESULTS", set()), E.get("CONSCIENCE_RESULT", set()), E.get("IDMA_RESULT", set())
    if not con:
        return None
    cs, ds = any(m.startswith("csdma") for m in dma), any(m.startswith("dsdma") for m in dma)
    # a thought whose voice judge did not run has no iris_v_failed; any shard's *_failed member marks the generation
    failed = con & {"iris_v_failed", "iris_f_failed", "iris_g_failed"}
    # a thought whose judges did not run at all (a ponder skips them) carries no judge member: its evaluators decide
    judged = con & {"iris_v", "iris_f", "iris_g", "iris_v_failed", "iris_f_failed", "iris_g_failed", "entropy_passed", "coherence_passed"}
    if (failed or not judged) and not cs and not ds and "idma_rule_outcome" in idma:
        return "2-1-1-3"
    if con & {"iris_v", "iris_f", "iris_g"} and not failed and cs and ds:
        return "4-1-1-1-3"
    if "entropy_passed" in con and cs and ds:
        return "4-1-1-4"
    return "unrecognised"


def from_stream(E):
    dma, con, idma = E.get("dma_results", set()), E.get("conscience_result", set()), E.get("idma_result", set())
    if not con:
        return None
    cs, ds = "csdma" in dma, "dsdma" in dma
    shards = SHARD_STREAM <= con
    if shards and not cs and not ds and "rule_outcome" in idma:
        return "2-1-1-3"
    if shards and cs and ds:
        return "4-1-1-1-3"
    if "entropy_passed" in con and "coherence_passed" in con and cs and ds:
        return "4-1-1-4"
    return "unrecognised"


def from_handlers(H):
    if not H:
        return None
    cs = "CSDMAEvaluator" in H and "BaseDSDMA" in H
    no_cs = "CSDMAEvaluator" not in H and "BaseDSDMA" not in H
    # 2-1-1-3: the shard handlers, no common-sense or domain evaluator, and the rules evaluator called
    if HANDLERS["4-1-1-1-3"] <= H and no_cs and "IDMAEvaluator" in H:
        return "2-1-1-3"
    for p, need in HANDLERS.items():
        if need <= H and cs:
            return p
    return "unrecognised"


def traces_of(f):
    try:
        o = json.load(open(f))
    except (ValueError, OSError):
        return []
    if isinstance(o, dict) and "components" in o:
        return [o]
    if isinstance(o, dict) and isinstance(o.get("events"), list):
        return [e.get("trace") for e in o["events"] if isinstance(e, dict) and isinstance(e.get("trace"), dict)]
    return []


def detect(run):
    T, S = collections.defaultdict(set), collections.defaultdict(set)
    H = set()
    fmt, lvl, kinds, agentv, models, served = (collections.Counter() for _ in range(6))
    ntr = nstream = nraw = 0
    for f in sorted(glob.glob(os.path.join(run, "**", "m4-traces-*", "**", "*.json"), recursive=True)):
        for t in traces_of(f):
            ntr += 1
            fmt[str(t.get("trace_schema_version") or (t.get("deployment_profile") or {}).get("trace_format_version") or "?")] += 1
            lvl[t.get("trace_level") or "?"] += 1
            for c in t.get("components") or []:
                d = c.get("data") or {}
                T[c.get("event_type")] |= set(d)
                if isinstance(d.get("run_kind"), str):
                    kinds[d["run_kind"]] += 1
                if c.get("event_type") == "LLM_CALL" and (d.get("served_model") or d.get("model")):
                    models[d.get("served_model") or d.get("model")] += 1
    for f in sorted(glob.glob(os.path.join(run, "**", "reasoning_stream.jsonl"), recursive=True)):
        nstream += 1
        for i, line in enumerate(open(f, errors="replace")):
            if i > 4000:
                break
            try:
                o = json.loads(line)
            except ValueError:
                continue
            S[o.get("event_type")] |= set(o)
            if o.get("event_type") == "llm_call" and (o.get("served_model") or o.get("model")):
                models[o.get("served_model") or o.get("model")] += 1
    for f in sorted(glob.glob(os.path.join(run, "**", "m4-raw-*", "*.jsonl"), recursive=True)):
        nraw += 1
        for line in open(f, errors="replace"):
            try:
                o = json.loads(line)
            except ValueError:
                continue
            if o.get("event") == "system":
                if o.get("ciris_version_constant"):
                    agentv[o["ciris_version_constant"]] += 1
                if o.get("model"):
                    served[o["model"]] += 1
            if o.get("event") == "probe":
                for c in ((o.get("stream") or {}).get("llm_calls") or []):
                    if isinstance(c, dict) and c.get("handler"):
                        H.add(c["handler"])
    got = {"trace": from_trace(T), "stream": from_stream(S), "episode record": from_handlers(H)}
    present = {k: v for k, v in got.items() if v}
    vals = set(present.values())
    if not present:
        pipeline, src = "not recorded", None
    elif len(vals) > 1:
        pipeline, src = "unrecognised", "the sources disagree: " + ", ".join(f"{k} {v}" for k, v in present.items())
    else:
        pipeline, src = vals.pop(), next(iter(present))
    man_p = os.path.join(run, "m4-frozen-cases", "run-manifest.json")
    man = json.load(open(man_p)) if os.path.exists(man_p) else {}
    # mock: the run's model calls all served by the mock model, or its traces all say run_kind mock, or the
    # manifest says mock_llm; live: a real model served a call; otherwise read from the episode record's model
    if man.get("mock_llm") is True or (models and set(models) <= {"mock-model", "mock"}) or (kinds and set(kinds) <= {"mock"}):
        mock = True
    elif models or served:
        mock = not (set(models) | set(served)) - {"mock-model", "mock"}
    else:
        mock = None
    return {"pipeline": pipeline, "pipeline_from": src, "sources": present, "traces": ntr, "streams": nstream,
            "episode_files": nraw, "trace_format": dict(fmt), "trace_level": dict(lvl), "run_kind": dict(kinds),
            "agent_version": sorted(agentv), "models": sorted(set(models) | set(served)), "mock": mock}


if __name__ == "__main__":
    print(json.dumps(detect(sys.argv[1]), indent=1))
