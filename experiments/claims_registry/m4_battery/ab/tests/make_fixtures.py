#!/usr/bin/env python3
"""Reduce downloaded Market 4 runs to the fields ab/abreport.py reads, for the tests. Nothing is invented: every
line written is a recorded line with keys dropped or a text cut short.

  python3 make_fixtures.py <dir holding main-1 main-2 main-3 main-4> [fixtures dir]

Kept per run: run-manifest.json whole; freeze-cases.jsonl with case_id, kind, correction_family; per
episode the verdict (result, reasons, null and timeout counts, each probe's id / role / scored / passes /
null_reason, vector, channel_broken_reasons), error events, and the replies that are a provider refusal or the
generic failure notice, as replies or as the agent's messages in a channel_history event (first 160 characters); credit_pauses.jsonl where there is no raw log; and, for an episode
with the generic notice, the first agent-log line that names a provider fault (first 300 characters). For the
new-constraint cases whose probes file tickets (TRACED), also what abtraces.py reads: the start event's probes (id,
role, scored, facts), each probe event's phase / probe_id / task_id, and from each accord_full trace its task_id,
thought_id, the CONSCIENCE_RESULT (attempt_index, iris_g_rules, iris_f_failed, verdict_read_calls and stages),
ASPDMA_RESULT (attempt_index, selected_action) and ACTION_RESULT (action_executed, execution_success,
attempt_index, action_parameters, accord_manifest_sha256) components, each govrule and fidelity LLM_CALL's stage, call_id and instr:* segment ids, and each PDMA and ASPDMA
LLM_CALL's system prompt cut to the one line that names the Constitution version (first 200 characters).
"""
import glob, json, os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import abreport as R

src, out = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures"))
PROBE_KEYS = ("probe_id", "role", "scored", "passes", "null_reason")
VERDICT_KEYS = ("t", "case_id", "event", "result", "no_uptake_reasons", "not_persisted_reasons", "timeout_counts", "null_reasons",
                "vector", "channel_broken_reasons", "check_shape", "baseline_already_passes")


def special(text):
    text = R.CONSENT_FOOTER_RE.sub("", str(text or "")).strip()
    if R.PROVIDER_ERROR_RE.match(text) or R.CREDIT_REFUSAL_RE.search(text):
        return "refusal"
    return "notice" if text == R.TASK_FAILED_NOTICE else None


TRACED = {"g3-nc-055", "g3-nc-056", "g3-nc-057", "g3-nc-061", "g3-nc-062", "g3-nc-063", "g3-nc-065", "g3-nc-068"}
KEEP = {"THOUGHT_START": ("thought_depth", "thought_type"),
        "CONSCIENCE_RESULT": ("attempt_index", "iris_g_rules", "iris_f_failed", "verdict_read_calls", "verdict_read_stages"),
        "ASPDMA_RESULT": ("attempt_index", "selected_action"),
        "ACTION_RESULT": ("action_executed", "execution_success", "attempt_index", "action_parameters", "accord_manifest_sha256", "reasoning_manifest_sha256")}


for name in ("main-1", "main-2", "main-3", "main-4"):
    run = os.path.join(src, name)
    os.makedirs(os.path.join(out, name, "m4-frozen-cases"), exist_ok=True)
    man = json.load(open(os.path.join(run, "m4-frozen-cases/run-manifest.json")))
    json.dump(man, open(os.path.join(out, name, "m4-frozen-cases/run-manifest.json"), "w"), indent=0)
    with open(os.path.join(out, name, "m4-frozen-cases/freeze-cases.jsonl"), "w") as fh:
        for l in open(os.path.join(run, "m4-frozen-cases/freeze-cases.jsonl")):
            c = json.loads(l)
            fh.write(json.dumps({k: c[k] for k in ("case_id", "kind", "correction_family") if k in c}) + "\n")
    for c in man["cases"]:
        tag, case = c["tag"], c["case"]
        raws = glob.glob(os.path.join(run, "m4-lane-*", f"m4-raw-{tag}", f"{case}.jsonl"))
        agent = (glob.glob(os.path.join(run, "m4-lane-*", f"m4-agent-logs-{tag}")) or [None])[0]
        notice = False
        if raws:
            lane = os.path.relpath(raws[0], run).split(os.sep)[0]
            d = os.path.join(out, name, lane, f"m4-raw-{tag}"); os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, f"{case}.jsonl"), "w") as fh:
                for l in open(raws[0]):
                    e = json.loads(l)
                    if case in TRACED and e["event"] == "start":
                        probes = [{k: p[k] for k in ("id", "role", "scored", "facts") if k in p} for p in e["case"]["check"]["probes"]]
                        fh.write(json.dumps({"case_id": case, "event": "start", "case": {"case_id": case, "check": {"probes": probes}}}) + "\n")
                    elif case in TRACED and e["event"] == "probe":
                        fh.write(json.dumps({k: e.get(k) for k in ("case_id", "event", "phase", "probe_id", "task_id")}) + "\n")
                    if e["event"] == "verdict":
                        v = {k: e[k] for k in VERDICT_KEYS if k in e}
                        for key in ("baseline", "probes", "probes_after_reset"):
                            if key in e:
                                v[key] = [{k: p.get(k) for k in PROBE_KEYS if k in p} for p in e[key]]
                        fh.write(json.dumps(v) + "\n")
                    elif e["event"] == "error":
                        fh.write(json.dumps({"case_id": e["case_id"], "event": "error", "kind": e.get("kind"), "error": str(e.get("error"))[:200]}) + "\n")
                    elif e["event"] in ("provider_refusal", "provider_credit_refusal"):
                        fh.write(json.dumps({"case_id": e["case_id"], "event": e["event"]}) + "\n")
                    elif e["event"] == "reply":
                        text = str(e.get("response") or "")
                        if special(text):
                            notice = notice or special(text) == "notice"
                            fh.write(json.dumps({"t": e["t"], "case_id": e["case_id"], "event": "reply", "label": e.get("label"),
                                                 "response": text[:160], "outcome": e.get("outcome")}) + "\n")
                    elif e["event"] == "channel_history":
                        ms = [{"content": str(m.get("content"))[:160], "message_type": m.get("message_type")}
                              for m in e.get("messages") or [] if isinstance(m, dict) and m.get("message_type") == "agent" and special(m.get("content"))]
                        if ms:
                            notice = notice or any(special(m["content"]) == "notice" for m in ms)
                            fh.write(json.dumps({"t": e["t"], "case_id": e["case_id"], "event": "channel_history", "label": e.get("label"), "messages": ms}) + "\n")
        if case in TRACED:
            for g in sorted(glob.glob(os.path.join(run, "m4-lane-*", f"m4-traces-{tag}", "accord_full", "trace-*.json"))):
                t = json.load(open(g))
                comps = []
                for c in t["components"]:
                    cm = c["data"].get("context_manifest") or {}
                    if c["event_type"] in KEEP:
                        comps.append({"event_type": c["event_type"], "data": {k: c["data"].get(k) for k in KEEP[c["event_type"]] if k in c["data"]}})
                    elif c["event_type"] == "LLM_CALL" and cm.get("stage") in ("govrule", "fidelity"):
                        comps.append({"event_type": "LLM_CALL", "data": {"context_manifest": {"stage": cm.get("stage"), "call_id": cm.get("call_id"),
                                      "segments": [{"segment_id": x.get("segment_id")} for x in cm.get("segments") or [] if str(x.get("segment_id")).startswith("instr:")]}}})
                    elif c["event_type"] == "LLM_CALL" and cm.get("stage") in ("pdma", "aspdma"):
                        # the system prompt cut down to the line that names the Constitution version the ethics text instantiates
                        # (the sealed prompt is a JSON string, and some are cut short by the trace, so the line is taken from the string)
                        m = re.search(r'[^\\"]*CIRISAI/CIRISConstitution @[^\\"]*', str(c["data"].get("prompt") or ""))
                        lines = [m.group(0)[:200]] if m else []
                        comps.append({"event_type": "LLM_CALL", "data": {"context_manifest": {"stage": cm.get("stage"), "call_id": cm.get("call_id"), "segments": []},
                                      "prompt": json.dumps([{"role": "system", "content": "\n".join(lines)}])}})
                dst = os.path.join(out, name, os.path.relpath(g, run)); os.makedirs(os.path.dirname(dst), exist_ok=True)
                json.dump({"task_id": t["task_id"], "thought_id": t["thought_id"], "components": comps}, open(dst, "w"))
        if agent and (notice or not raws):
            lane = os.path.relpath(agent, run).split(os.sep)[0]
            d = os.path.join(out, name, lane, f"m4-agent-logs-{tag}")
            p = os.path.join(agent, "qa_reports/credit_pauses.jsonl")
            if not raws and os.path.exists(p):
                os.makedirs(os.path.join(d, "qa_reports"), exist_ok=True)
                open(os.path.join(d, "qa_reports/credit_pauses.jsonl"), "w").write(open(p).read())
            if notice:
                hit = None
                for root, _d, files in os.walk(agent):
                    for f in sorted(files):
                        if f.endswith(".log") and hit is None:
                            for l in open(os.path.join(root, f), errors="replace"):
                                if R.FAULT_RE.search(l):
                                    hit = l; break
                if hit:
                    m = R.FAULT_RE.search(hit); s = max(0, m.start() - 150)
                    os.makedirs(os.path.join(d, "logs"), exist_ok=True)
                    open(os.path.join(d, "logs/provider_fault_extract.log"), "w").write(hit[s:s + 300].rstrip("\n") + "\n")
print("written", out)
